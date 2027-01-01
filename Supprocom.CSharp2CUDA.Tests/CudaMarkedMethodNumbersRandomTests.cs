using System.Collections.Immutable;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodNumbersRandomTests
{
    private static readonly int[] RandomTestSeeds = [0, 42, -1, int.MinValue, int.MaxValue];
    private static readonly string[] RoundArgs = ["a", "2", "1"];
    private static readonly string[] SingleZArg = ["z"];
    private static readonly string[] PairAbArgs = ["a", "b"];

    private static readonly decimal[] DecimalEdgePairs =
    [
        0m, -0m, 0.0m, -0.0m, 0.1m, 0.2m, 0.3m, 1.0m, 2.00m, -1.5m,
        2.5m, 3.5m, -2.5m, -3.5m, 1.225m, 1.235m, 1.2251m,
        123456789012.345678m,
        -98765432109.876543m
    ];

    private static readonly float[] HalfFloatSamples =
    [
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, 3.140625f,
        65504.0f, -65504.0f, 65519.996f, 65520.0f, 100000.0f,
        6.1035156e-5f, 6.097555e-5f, 5.9604645e-8f, 2.9802322e-8f, 1.0e-10f,
        float.PositiveInfinity, float.NegativeInfinity, float.NaN
    ];

    [Fact]
    public void RandomSeededNet5CompatMatchesSystemRandomBitForBitAcrossSeedsAndMethods()
    {
        foreach (var seed in RandomTestSeeds)
            AssertRandomParityForSeed(seed);
    }

    [Fact]
    public void RandomInvalidBoundsReportArgumentOutOfRangeAndNextInt64StaysInRange()
    {
        var rng = ParityRandom.Seed(42);
        var err = 0;
        _ = rng.NextMax(-1, ref err, 11);
        Assert.Equal(11, err);

        err = 0;
        _ = rng.NextRange(10, 5, ref err, 12);
        Assert.Equal(12, err);

        err = 0;
        for (var i = 0; i < 200; i++)
        {
            var full = rng.NextInt64();
            Assert.InRange(full, 0L, long.MaxValue - 1L);
            var bounded = rng.NextInt64Range(-1000L, 1000L, ref err, 13);
            Assert.Equal(0, err);
            Assert.InRange(bounded, -1000L, 999L);
        }
    }

    [Fact]
    public void RandomParameterlessConstructorAndSharedAreRefusedWithCs2Cuda061()
    {
        const string source = """
            using System;
            public static class RandomSample
            {
                public static int UseRandom()
                {
                    var a = new Random();
                    var b = new Random(42);
                    var c = Random.Shared;
                    return a.Next() + b.Next(10) + c.Next();
                }
            }
            """;

        var reading = CudaCompilationAnalysis.Read(CudaTestCompiler.CreateCompilation(source));
        var tree = reading.Compilation.SyntaxTrees[0];
        var model = reading.GetSemanticModel(tree);
        var root = tree.GetRoot();
        var caller = FindFirstMethodSymbol(root, model);
        var creations = root.DescendantNodes().OfType<ObjectCreationExpressionSyntax>().ToArray();
        Assert.Equal(2, creations.Length);

        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
        var context = new MarkedContext(reading, new CudaTranspilationOptions(), diagnostics);
        VerifyRandomConstructors(creations, model, caller, context, diagnostics);
        VerifySharedRandomRefusal(root, model, caller, context, diagnostics);
    }

    [Fact]
    public void RandomHelperSourceAndCallTranslationCoverAllSeededOperations()
    {
        Assert.Contains("struct csharp2cuda_random", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_seed(int seed)", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_max(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_range(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_double(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_single(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_int64(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_bytes(", MarkedRandomHelper.RandomHelper, StringComparison.Ordinal);
        Assert.Equal("csharp2cuda_random_seed(42)", MarkedRandomHelper.TranslateSeedConstructor("42"));
    }

    [Fact]
    public void DecimalLiteralFormattingMatchesDecimalGetBits()
    {
        Assert.Equal("{ 1u, 0u, 0u, 0x00010000u }", MarkedNumericTypes.FormatDecimalInitializer(0.1m));
        Assert.Equal("csharp2cuda_decimal{ 1u, 0u, 0u, 0x00010000u }", MarkedNumericTypes.FormatDecimalLiteral(0.1m));
        Assert.Equal("{ 0u, 0u, 0u, 0x80010000u }", MarkedNumericTypes.FormatDecimalInitializer(-0.0m));
        Assert.Equal("{ 4294967295u, 4294967295u, 4294967295u, 0x00000000u }", MarkedNumericTypes.FormatDecimalInitializer(decimal.MaxValue));
        Assert.Equal("{ 4294967295u, 4294967295u, 4294967295u, 0x80000000u }", MarkedNumericTypes.FormatDecimalInitializer(decimal.MinValue));
        Assert.True(MarkedNumericTypes.TryFormatLiteral(0.1m, null, forStaticInitializer: true, out var lit));
        Assert.Equal("{ 1u, 0u, 0u, 0x00010000u }", lit);
    }

    [Fact]
    public void DecimalParityMatchesRealNetDecimalOnArithmeticRoundingOverflowAndRemainder()
    {
        VerifyDecimalAddSubMulEdgeCases();
        VerifyDecimalScaleAndOverflowEdgeCases();
        VerifyDecimalDivisionAndRemainderEdgeCases();
        VerifyDecimalRoundingAndConversions();
    }

    [Fact]
    public void HalfParityMatchesSystemHalfBitForBitWithoutCudaHalfDependency()
    {
        Assert.DoesNotContain("__half", MarkedNumericTypes.HalfHelper, StringComparison.Ordinal);
        Assert.DoesNotContain("cuda_fp16", MarkedNumericTypes.HalfHelper, StringComparison.Ordinal);
        Assert.Equal("csharp2cuda_half{ 0x3c00u }", MarkedNumericTypes.FormatHalfLiteral((Half)1.0));
        Assert.Equal("{ 0x8000u }", MarkedNumericTypes.FormatHalfLiteral((Half)(-0.0), forStaticInitializer: true));
        VerifyHalfConversionParity();
        VerifyHalfArithmeticParity();
    }

    [Fact]
    public void Int128AndUInt128ParityAndExtensionOfMarkedExactSumHelpers()
    {
        Assert.DoesNotContain("struct csharp2cuda_i128", MarkedNumericTypes.Int128ExtendedHelper, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_u128", MarkedNumericTypes.Int128ExtendedHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i128_mul_checked(", MarkedNumericTypes.Int128ExtendedHelper, StringComparison.Ordinal);
        Assert.Equal("csharp2cuda_i128{ (-9223372036854775807LL - 1LL), 0ull }", MarkedNumericTypes.FormatInt128Literal(Int128.MinValue));
        Assert.Equal("csharp2cuda_u128{ 18446744073709551615ull, 18446744073709551615ull }", MarkedNumericTypes.FormatUInt128Literal(UInt128.MaxValue));

        VerifyInt128ArithmeticParity();
        VerifyInt128CheckedOverflowParity();
        VerifyUInt128ArithmeticParity();
    }

    [Fact]
    public void ComplexParityMatchesSystemNumericsComplexIncludingExtremeMagnitudes()
    {
        Complex[] values =
        [
            new(3.0, 4.0),
            new(-1.5, 2.25),
            new(1e200, 1e200),
            new(1e200, -1e200),
            new(1e308, 1e308),
            new(1e-308, 1e-308),
            new(0.0, -5.0),
            new(double.PositiveInfinity, double.NaN),
            new(double.NaN, double.NegativeInfinity)
        ];

        foreach (var value in values)
            AssertComplexUnaryParity(value);

        AssertComplexPairParity(new Complex(3.0, 4.0), new Complex(-1.5, 2.25));
        AssertComplexPairParity(new Complex(1e200, 1e200), new Complex(1e200, -1e200));
        AssertComplexPairParity(new Complex(1e-200, -2e-200), new Complex(3e-200, 4e-200));
    }

    [Fact]
    public void BigIntegerParityMatchesSystemNumericsBigIntegerAcrossMultiLimbOperations()
    {
        Assert.Contains("struct csharp2cuda_bigint", MarkedNumericTypes.BigIntegerHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<unsigned int>(", MarkedNumericTypes.BigIntegerHelper, StringComparison.Ordinal);

        BigInteger[] values =
        [
            BigInteger.Zero,
            BigInteger.One,
            BigInteger.MinusOne,
            new BigInteger(long.MaxValue) * new BigInteger(long.MaxValue),
            -(new BigInteger(ulong.MaxValue) << 40) - 123456789,
            (BigInteger.One << 130) + 0x55AA55AA55AA55AAUL,
            -(BigInteger.One << 97) + 777
        ];

        foreach (var a in values)
        {
            VerifyBigIntUnary(a);
            foreach (var b in values)
                VerifyBigIntPair(a, b);
        }
    }

    [Fact]
    public void VectorScalarizedParityAndStaticPropertyLoweringMatchNet()
    {
        Assert.Contains("struct csharp2cuda_vec256", MarkedNumericTypes.VectorHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_vec_dot", MarkedNumericTypes.VectorHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_vec_sum", MarkedNumericTypes.VectorHelper, StringComparison.Ordinal);

        var a = Vector256.Create(1.5, -2.25, 4.0, 9.0);
        var b = Vector256.Create(0.5, 3.0, -2.0, 3.0);
        var pa = new ParityVec256Double(1.5, -2.25, 4.0, 9.0);
        var pb = new ParityVec256Double(0.5, 3.0, -2.0, 3.0);

        AssertVec256Equal(Vector256.Add(a, b), ParityVec256Double.Add(pa, pb));
        AssertVec256Equal(Vector256.Subtract(a, b), ParityVec256Double.Sub(pa, pb));
        AssertVec256Equal(Vector256.Multiply(a, b), ParityVec256Double.Mul(pa, pb));
        AssertVec256Equal(Vector256.Divide(a, b), ParityVec256Double.Div(pa, pb));
        AssertVec256Equal(Vector256.Min(a, b), ParityVec256Double.Min(pa, pb));
        AssertVec256Equal(Vector256.Max(a, b), ParityVec256Double.Max(pa, pb));
        AssertVec256Equal(Vector256.Abs(a), ParityVec256Double.Abs(pa));
        AssertVec256Equal(Vector256.Sqrt(Vector256.Abs(a)), ParityVec256Double.Sqrt(ParityVec256Double.Abs(pa)));
        AssertVec256Equal(Vector256.Create(7.25), ParityVec256Double.Create(7.25));
        AssertVec256Equal(a.WithElement(2, 11.5), pa.WithElement(2, 11.5, out var err));
        Assert.Equal(0, err);
        Assert.Equal(BitConverter.DoubleToInt64Bits(Vector256.Sum(a)), BitConverter.DoubleToInt64Bits(ParityVec256Double.Sum(pa)));
        Assert.Equal(BitConverter.DoubleToInt64Bits(Vector256.Dot(a, b)), BitConverter.DoubleToInt64Bits(ParityVec256Double.Dot(pa, pb)));
        Assert.Equal(BitConverter.DoubleToInt64Bits(a.GetElement(3)), BitConverter.DoubleToInt64Bits(pa.GetElement(3, out err)));
        Assert.Equal(0, err);
        _ = pa.GetElement(4, out err);
        Assert.Equal(1, err);
    }

    [Fact]
    public void NumericTypeOperatorAndMethodTranslationHelpersEmitExpectedCudaCalls()
    {
        Assert.True(MarkedNumericTypes.TryTranslateBinaryOperator(MarkedNumericTypes.NumericTypeKind.Decimal, "+", "a", "b", false, "error", "1", "2", "mem", "3", out var decAdd));
        Assert.Equal("csharp2cuda_decimal_add(a, b, error, 1)", decAdd);
        Assert.True(MarkedNumericTypes.TryTranslateBinaryOperator(MarkedNumericTypes.NumericTypeKind.Half, "*", "a", "b", false, "error", "1", "2", "mem", "3", out var halfMul));
        Assert.Equal("csharp2cuda_half_mul(a, b)", halfMul);
        Assert.True(MarkedNumericTypes.TryTranslateBinaryOperator(MarkedNumericTypes.NumericTypeKind.Int128, "+", "a", "b", true, "error", "4", "2", "mem", "3", out var i128Add));
        Assert.Equal("csharp2cuda_i128_add_checked(a, b, error, 4)", i128Add);
        Assert.True(MarkedNumericTypes.TryTranslateBinaryOperator(MarkedNumericTypes.NumericTypeKind.Complex, "/", "a", "b", false, "error", "1", "2", "mem", "3", out var cDiv));
        Assert.Equal("csharp2cuda_complex_div(a, b)", cDiv);
        Assert.True(MarkedNumericTypes.TryTranslateBinaryOperator(MarkedNumericTypes.NumericTypeKind.BigInteger, "+", "a", "b", false, "error", "1", "2", "mem", "5", out var biAdd));
        Assert.Equal("csharp2cuda_bigint_add(a, b, mem, error, 5)", biAdd);
        Assert.True(MarkedNumericTypes.TryTranslateUnaryOperator(MarkedNumericTypes.NumericTypeKind.BigInteger, "~", "a", false, "error", "1", "mem", "5", out var biNot));
        Assert.Equal("csharp2cuda_bigint_not(a, mem, error, 5)", biNot);
        Assert.True(MarkedNumericTypes.TryTranslateDecimalMethod("Round", RoundArgs, "error", "6", out var decRound));
        Assert.Equal("csharp2cuda_decimal_round(a, 2, 1, error, 6)", decRound);
        Assert.True(MarkedNumericTypes.TryTranslateComplexMethod("Abs", SingleZArg, out var cAbs));
        Assert.Equal("csharp2cuda_complex_magnitude(z)", cAbs);
        Assert.True(MarkedNumericTypes.TryTranslateBigIntegerMethod("GreatestCommonDivisor", PairAbArgs, "mem", "error", "2", "5", out var gcd));
        Assert.Equal("csharp2cuda_bigint_gcd(a, b, mem, error, 2, 5)", gcd);
        Assert.True(MarkedNumericTypes.TryTranslateVectorMethod(MarkedNumericTypes.NumericTypeKind.Vector256, "double", "Dot", PairAbArgs, "error", "7", out var vDot));
        Assert.Equal("csharp2cuda_vec_dot<csharp2cuda_vec256<double>, double>(a, b)", vDot);
    }

    [Fact]
    public void RoslynTypeClassificationCudaTypeFormattingAndVectorConstantsWorkForAllNumericTypes()
    {
        const string source = """
            using System;
            using System.Numerics;
            using System.Runtime.Intrinsics;
            public static class NumericTypesSample
            {
                public static void Use(
                    decimal d,
                    Half h,
                    Int128 i128,
                    UInt128 u128,
                    Complex c,
                    BigInteger bi,
                    Vector64<float> v64,
                    Vector128<int> v128,
                    Vector256<double> v256,
                    Vector<double> v)
                {
                    var accel = Vector.IsHardwareAccelerated;
                    var c256 = Vector256<double>.Count;
                    var c128 = Vector128<int>.Count;
                    var c64 = Vector64<float>.Count;
                    var cv = Vector<double>.Count;
                }
            }
            """;

        var compilation = CudaTestCompiler.CreateCompilation(source);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree);
        var root = tree.GetRoot();
        var method = FindFirstMethodSymbol(root, model);

        VerifyClassifiedParameterTypes(method);
        VerifyVectorStaticProperties(root, model);
    }

    private static IMethodSymbol FindFirstMethodSymbol(SyntaxNode root, SemanticModel model)
    {
        var methodSyntax = root.DescendantNodes().OfType<MethodDeclarationSyntax>().First();
        var symbol = model.GetDeclaredSymbol(methodSyntax) as IMethodSymbol;
        Assert.NotNull(symbol);
        return symbol;
    }

    private static void VerifyRandomConstructors(
        ObjectCreationExpressionSyntax[] creations,
        SemanticModel model,
        IMethodSymbol caller,
        MarkedContext context,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var badCtor = model.GetSymbolInfo(creations[0]).Symbol as IMethodSymbol;
        var goodCtor = model.GetSymbolInfo(creations[1]).Symbol as IMethodSymbol;
        Assert.NotNull(badCtor);
        Assert.NotNull(goodCtor);
        Assert.True(MarkedRandomHelper.IsParameterlessRandomConstructor(badCtor));
        Assert.True(MarkedRandomHelper.IsSeededRandomConstructor(goodCtor));

        Assert.True(MarkedRandomHelper.TryValidateRandomConstructor(goodCtor, caller, creations[1].GetLocation(), context));
        Assert.True(diagnostics.Count == 0);

        Assert.False(MarkedRandomHelper.TryValidateRandomConstructor(badCtor, caller, creations[0].GetLocation(), context));
        Assert.True(diagnostics.Count == 1);
        Assert.Equal("CS2CUDA061", diagnostics[0].Id);
        Assert.Equal(DiagnosticSeverity.Error, diagnostics[0].Severity);
        Assert.Contains("Pass a seed", diagnostics[0].GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    private static void VerifySharedRandomRefusal(
        SyntaxNode root,
        SemanticModel model,
        IMethodSymbol caller,
        MarkedContext context,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var sharedAccess = root.DescendantNodes()
            .OfType<MemberAccessExpressionSyntax>()
            .First(static m => string.Equals(m.Name.Identifier.ValueText, "Shared", StringComparison.Ordinal));
        var sharedProp = model.GetSymbolInfo(sharedAccess).Symbol as IPropertySymbol;
        Assert.NotNull(sharedProp);
        Assert.True(MarkedRandomHelper.IsSharedRandomProperty(sharedProp));
        MarkedRandomHelper.RefuseSharedRandom(sharedProp, caller, sharedAccess.GetLocation(), context);
        Assert.Equal(2, diagnostics.Count);
        Assert.Equal("CS2CUDA061", diagnostics[1].Id);
        Assert.Contains("Pass a seed", diagnostics[1].GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    private static void VerifyClassifiedParameterTypes(IMethodSymbol method)
    {
        string[] expectedTypes =
        [
            "csharp2cuda_decimal", "csharp2cuda_half", "csharp2cuda_i128", "csharp2cuda_u128",
            "csharp2cuda_complex", "csharp2cuda_bigint",
            "csharp2cuda_vec64<float>", "csharp2cuda_vec128<int>", "csharp2cuda_vec256<double>", "csharp2cuda_vec<double>"
        ];

        var index = 0;
        foreach (var param in method.Parameters)
        {
            Assert.True(MarkedNumericTypes.IsSupportedNumericType(param.Type));
            Assert.True(MarkedNumericTypes.TryFormatCudaType(param.Type, FormatSimpleElementType, out var cudaType));
            Assert.Equal(expectedTypes[index], cudaType);
            Assert.Equal(index == 5, MarkedNumericTypes.RequiresMemoryArena(param.Type));
            index++;
        }

        Assert.Equal(expectedTypes.Length, index);
    }

    private static void VerifyVectorStaticProperties(SyntaxNode root, SemanticModel model)
    {
        var memberAccesses = root.DescendantNodes().OfType<MemberAccessExpressionSyntax>().ToArray();
        string[] expectedProps = ["false", "4", "4", "2", "2"];
        Assert.Equal(expectedProps.Length, memberAccesses.Length);
        for (var i = 0; i < expectedProps.Length; i++)
        {
            var prop = model.GetSymbolInfo(memberAccesses[i]).Symbol as IPropertySymbol;
            Assert.NotNull(prop);
            Assert.True(MarkedNumericTypes.TryTranslateVectorStaticProperty(prop, out var expr));
            Assert.Equal(expectedProps[i], expr);
        }
    }

    private static string FormatSimpleElementType(ITypeSymbol type) => type.SpecialType switch
    {
        SpecialType.System_Single => "float",
        SpecialType.System_Double => "double",
        SpecialType.System_Int32 => "int",
        _ => type.Name
    };

#pragma warning disable CA5394 // Testing deterministic System.Random parity against .NET.
    private static void AssertRandomParityForSeed(int seed)
    {
        var net1 = new Random(seed);
        var c2c1 = ParityRandom.Seed(seed);
        var err = 0;
        for (var i = 0; i < 1000; i++)
        {
            Assert.Equal(net1.Next(), c2c1.Next());
            Assert.Equal(net1.Next(100), c2c1.NextMax(100, ref err, 1));
            Assert.Equal(net1.Next(-50, 50), c2c1.NextRange(-50, 50, ref err, 1));
            Assert.Equal(
                BitConverter.DoubleToInt64Bits(net1.NextDouble()),
                BitConverter.DoubleToInt64Bits(c2c1.NextDouble()));
            Assert.Equal(0, err);
        }

        var net2 = new Random(seed);
        var c2c2 = ParityRandom.Seed(seed);
        for (var i = 0; i < 250; i++)
        {
            Assert.Equal(net2.Next(int.MinValue, int.MaxValue), c2c2.NextRange(int.MinValue, int.MaxValue, ref err, 1));
            Assert.Equal(
                BitConverter.SingleToInt32Bits(net2.NextSingle()),
                BitConverter.SingleToInt32Bits(c2c2.NextSingle()));
            Assert.Equal(net2.NextInt64(), c2c2.NextInt64());
            Assert.Equal(net2.NextInt64(1_000_000_000_000L), c2c2.NextInt64Max(1_000_000_000_000L, ref err, 1));
            Assert.Equal(net2.NextInt64(-5_000_000_000L, 5_000_000_000L), c2c2.NextInt64Range(-5_000_000_000L, 5_000_000_000L, ref err, 1));
            Assert.Equal(net2.NextInt64(long.MinValue, long.MaxValue), c2c2.NextInt64Range(long.MinValue, long.MaxValue, ref err, 1));
            Assert.Equal(0, err);
        }

        var netBytes = new byte[64];
        var c2cBytes = new byte[64];
        net2.NextBytes(netBytes);
        c2c2.NextBytes(c2cBytes);
        for (var i = 0; i < netBytes.Length; i++)
            Assert.Equal(netBytes[i], c2cBytes[i]);
    }
#pragma warning restore CA5394

    private static void VerifyDecimalAddSubMulEdgeCases()
    {
        foreach (var a in DecimalEdgePairs)
        {
            var pa = ParityDecimal.FromDecimal(a);
            AssertDecimalBitsEqual(-a, ParityDecimal.Neg(pa));

            foreach (var b in DecimalEdgePairs)
            {
                var pb = ParityDecimal.FromDecimal(b);
                Assert.Equal(decimal.Compare(a, b), ParityDecimal.Compare(pa, pb));
                Assert.Equal(a == b, ParityDecimal.AreEqual(pa, pb));

                var err = 0;
                AssertDecimalBitsEqual(a + b, ParityDecimal.Add(pa, pb, ref err, 1));
                Assert.Equal(0, err);
                AssertDecimalBitsEqual(a - b, ParityDecimal.Sub(pa, pb, ref err, 1));
                Assert.Equal(0, err);
                AssertDecimalBitsEqual(a * b, ParityDecimal.Mul(pa, pb, ref err, 1));
                Assert.Equal(0, err);
            }
        }
    }

    private static void VerifyDecimalScaleAndOverflowEdgeCases()
    {
        var tiny = 0.0000000000000000000000000001m;
        var err = 0;
        AssertDecimalBitsEqual(tiny + tiny, ParityDecimal.Add(ParityDecimal.FromDecimal(tiny), ParityDecimal.FromDecimal(tiny), ref err, 1));
        Assert.Equal(0, err);
        AssertDecimalBitsEqual(1.0m + tiny, ParityDecimal.Add(ParityDecimal.FromDecimal(1.0m), ParityDecimal.FromDecimal(tiny), ref err, 1));
        AssertDecimalBitsEqual(1.0m + 0.00m, ParityDecimal.Add(ParityDecimal.FromDecimal(1.0m), ParityDecimal.FromDecimal(0.00m), ref err, 1));
        AssertDecimalBitsEqual(0.00m + 1.0m, ParityDecimal.Add(ParityDecimal.FromDecimal(0.00m), ParityDecimal.FromDecimal(1.0m), ref err, 1));
        AssertDecimalBitsEqual(0.00m - 1.0m, ParityDecimal.Sub(ParityDecimal.FromDecimal(0.00m), ParityDecimal.FromDecimal(1.0m), ref err, 1));
        AssertDecimalBitsEqual(1.00m - 1.0m, ParityDecimal.Sub(ParityDecimal.FromDecimal(1.00m), ParityDecimal.FromDecimal(1.0m), ref err, 1));
        AssertDecimalBitsEqual(tiny * tiny, ParityDecimal.Mul(ParityDecimal.FromDecimal(tiny), ParityDecimal.FromDecimal(tiny), ref err, 1));
        AssertDecimalBitsEqual(decimal.MaxValue + 0.00m, ParityDecimal.Add(ParityDecimal.FromDecimal(decimal.MaxValue), ParityDecimal.FromDecimal(0.00m), ref err, 1));
        Assert.Equal(0, err);

        var max = ParityDecimal.FromDecimal(decimal.MaxValue);
        AssertDecimalBitsEqual(decimal.MaxValue + 0.4m, ParityDecimal.Add(max, ParityDecimal.FromDecimal(0.4m), ref err, 7));
        Assert.Equal(0, err);
        _ = ParityDecimal.Add(max, ParityDecimal.FromDecimal(0.5m), ref err, 7);
        Assert.Equal(7, err);

        err = 0;
        _ = ParityDecimal.Mul(max, ParityDecimal.FromDecimal(2m), ref err, 8);
        Assert.Equal(8, err);

        err = 0;
        var bigA = ParityDecimal.FromDecimal(12345678901234567890.12345678m);
        var bigB = ParityDecimal.FromDecimal(-9876543210987654321.87654321m);
        AssertDecimalBitsEqual(
            12345678901234567890.12345678m + (-9876543210987654321.87654321m),
            ParityDecimal.Add(bigA, bigB, ref err, 9));
        Assert.Equal(0, err);
        _ = ParityDecimal.Mul(bigA, bigB, ref err, 9);
        Assert.Equal(9, err);
    }

    private static void VerifyDecimalDivisionAndRemainderEdgeCases()
    {
        (decimal A, decimal B)[] pairs =
        [
            (1m, 3m), (2m, 3m), (1.00m, 2m), (1.00m, 2.00m),
            (decimal.MaxValue, 2m), (decimal.MaxValue, 3m), (decimal.MaxValue, 7m),
            (10.5m, 3.00m), (5m, 2.00m), (-5m, 2m), (5m, -2m),
            (1m, 0.3m), (decimal.MaxValue, 3.0m), (0m, 5m)
        ];

        foreach (var (a, b) in pairs)
        {
            var pa = ParityDecimal.FromDecimal(a);
            var pb = ParityDecimal.FromDecimal(b);
            var err = 0;
            AssertDecimalBitsEqual(a / b, ParityDecimal.Div(pa, pb, ref err, 1, 2));
            Assert.Equal(0, err);
            var rem = ParityDecimal.Rem(pa, pb, ref err, 1);
            Assert.Equal(0, err);
            if ((a % b) == 0m)
                Assert.Equal(0, ParityDecimal.Compare(rem, ParityDecimal.FromDecimal(0m)));
            else
                AssertDecimalBitsEqual(a % b, rem);
        }

        var errDiv = 0;
        _ = ParityDecimal.Div(ParityDecimal.FromDecimal(1m), ParityDecimal.FromDecimal(0m), ref errDiv, 5, 6);
        Assert.Equal(5, errDiv);
        errDiv = 0;
        _ = ParityDecimal.Div(ParityDecimal.FromDecimal(decimal.MaxValue), ParityDecimal.FromDecimal(0.1m), ref errDiv, 5, 6);
        Assert.Equal(6, errDiv);
        errDiv = 0;
        _ = ParityDecimal.Div(ParityDecimal.FromDecimal(decimal.MaxValue), ParityDecimal.FromDecimal(0.3m), ref errDiv, 5, 6);
        Assert.Equal(6, errDiv);
    }

    private static void VerifyDecimalRoundingAndConversions()
    {
        decimal[] roundCases = [2.5m, 3.5m, -2.5m, -3.5m, 1.225m, 1.235m, 1.2251m, -0.1m, 0.9m, -1.9m];
        foreach (var x in roundCases)
            AssertDecimalRoundingCase(x);

        var convErr = 0;
        Assert.Equal(int.MinValue, ParityDecimal.ToInt32(ParityDecimal.FromInt32(int.MinValue), ref convErr, 1));
        Assert.Equal(long.MinValue, ParityDecimal.ToInt64(ParityDecimal.FromInt64(long.MinValue), ref convErr, 1));
        Assert.Equal(0, convErr);

        VerifyDecimalFromFloatEdgeCases();
        VerifyDecimalToFloatEdgeCases();
    }

    private static void VerifyDecimalFromFloatEdgeCases()
    {
        var convErr = 0;
        double[] doubles =
        [
            0.0, -0.0, 0.1, -0.1, 0.3, 1.5, 123456.789, -42.25, 1e-28, 1e28,
            123456789012344.5, 123456789012345.5, -123456789012344.5, -123456789012345.5,
            1.000000000000005, 1.0000000000000049, 5.000000000000001e-29
        ];
        foreach (var d in doubles)
        {
            var actual = ParityDecimal.FromDouble(d, ref convErr, 2);
            Assert.Equal(0, convErr);
            AssertDecimalBitsEqual((decimal)d, actual);
        }

        _ = ParityDecimal.FromDouble(double.NaN, ref convErr, 3);
        Assert.Equal(3, convErr);
        convErr = 0;
        AssertDecimalBitsEqual((decimal)0.1f, ParityDecimal.FromSingle(0.1f, ref convErr, 4));
        AssertDecimalBitsEqual((decimal)123456.7f, ParityDecimal.FromSingle(123456.7f, ref convErr, 4));
        Assert.Equal(0, convErr);
    }

    private static void VerifyDecimalToFloatEdgeCases()
    {
        decimal[] exactDoubleCases =
        [
            0.1000000000000000000000000000m,
            0.0000000000000000000000000001m,
            1.2345678901234567890123456789m,
            7.9228162514264337593543950335m,
            decimal.MaxValue,
            -9.8765432109876543210987654321m
        ];
        foreach (var dec in exactDoubleCases)
        {
            var expected = double.Parse(dec.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
            var actual = ParityDecimal.ToDouble(ParityDecimal.FromDecimal(dec));
            Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));
        }

        Assert.Equal(BitConverter.SingleToInt32Bits(16777216.0f), BitConverter.SingleToInt32Bits(ParityDecimal.ToSingle(ParityDecimal.FromDecimal(16777217.0m))));
        Assert.Equal(BitConverter.SingleToInt32Bits(16777218.0f), BitConverter.SingleToInt32Bits(ParityDecimal.ToSingle(ParityDecimal.FromDecimal(16777217.00000000000000000001m))));
        Assert.Equal(BitConverter.SingleToInt32Bits(16777220.0f), BitConverter.SingleToInt32Bits(ParityDecimal.ToSingle(ParityDecimal.FromDecimal(16777219.0m))));
    }

    private static void AssertDecimalRoundingCase(decimal x)
    {
        var px = ParityDecimal.FromDecimal(x);
        var err = 0;
        AssertDecimalBitsEqual(decimal.Truncate(x), ParityDecimal.Truncate(px));
        AssertDecimalBitsEqual(decimal.Floor(x), ParityDecimal.Floor(px));
        AssertDecimalBitsEqual(decimal.Ceiling(x), ParityDecimal.Ceiling(px));
        AssertDecimalBitsEqual(decimal.Round(x, 0, MidpointRounding.ToEven), ParityDecimal.Round(px, 0, 0, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 0, MidpointRounding.AwayFromZero), ParityDecimal.Round(px, 0, 1, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 0, MidpointRounding.ToZero), ParityDecimal.Round(px, 0, 2, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 0, MidpointRounding.ToNegativeInfinity), ParityDecimal.Round(px, 0, 3, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 0, MidpointRounding.ToPositiveInfinity), ParityDecimal.Round(px, 0, 4, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 2, MidpointRounding.ToEven), ParityDecimal.Round(px, 2, 0, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 2, MidpointRounding.AwayFromZero), ParityDecimal.Round(px, 2, 1, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 2, MidpointRounding.ToZero), ParityDecimal.Round(px, 2, 2, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 2, MidpointRounding.ToNegativeInfinity), ParityDecimal.Round(px, 2, 3, ref err, 9));
        AssertDecimalBitsEqual(decimal.Round(x, 2, MidpointRounding.ToPositiveInfinity), ParityDecimal.Round(px, 2, 4, ref err, 9));
        Assert.Equal(0, err);
        _ = ParityDecimal.Round(px, 0, -1, ref err, 10);
        Assert.Equal(10, err);
        err = 0;
        _ = ParityDecimal.Round(px, 0, 5, ref err, 11);
        Assert.Equal(11, err);
    }

    private static void VerifyHalfConversionParity()
    {
        foreach (var f in HalfFloatSamples)
        {
            var expected = (Half)f;
            var actual = ParityHalf.FromSingle(f);
            if (Half.IsNaN(expected))
            {
                Assert.True(ParityHalf.IsNaN(actual));
            }
            else
            {
                Assert.Equal(BitConverter.HalfToUInt16Bits(expected), actual.Bits);
                Assert.Equal(BitConverter.SingleToUInt32Bits((float)expected), BitConverter.SingleToUInt32Bits(ParityHalf.ToSingle(actual)));
            }
        }

        var doubleTrap = 1.0 + Math.Pow(2.0, -11) + Math.Pow(2.0, -30);
        Assert.Equal(BitConverter.HalfToUInt16Bits((Half)doubleTrap), ParityHalf.FromDouble(doubleTrap).Bits);
    }

    private static void VerifyHalfArithmeticParity()
    {
        Half[] ops = [(Half)0.5, (Half)1.25, (Half)(-2.5), (Half)0.0001, (Half)100.0];
        foreach (var opA in ops)
        {
            var a = new ParityHalf(BitConverter.HalfToUInt16Bits(opA));
            foreach (var opB in ops)
            {
                var b = new ParityHalf(BitConverter.HalfToUInt16Bits(opB));
                Assert.Equal(BitConverter.HalfToUInt16Bits(opA + opB), ParityHalf.Add(a, b).Bits);
                Assert.Equal(BitConverter.HalfToUInt16Bits(opA - opB), ParityHalf.Sub(a, b).Bits);
                Assert.Equal(BitConverter.HalfToUInt16Bits(opA * opB), ParityHalf.Mul(a, b).Bits);
                Assert.Equal(BitConverter.HalfToUInt16Bits(opA / opB), ParityHalf.Div(a, b).Bits);
            }
            if (opA >= Half.Zero)
                Assert.Equal(BitConverter.HalfToUInt16Bits(Half.Sqrt(opA)), ParityHalf.Sqrt(a).Bits);
        }
    }

    private static void VerifyInt128ArithmeticParity()
    {
        Int128[] values =
        [
            Int128.Zero, Int128.One, -Int128.One,
            new Int128(0x00000001_00000002UL, 0x00000003_00000004UL),
            -new Int128(0x00000000_80000000UL, 0x12345678_9ABCDEF0UL),
            Int128.MinValue, Int128.MaxValue
        ];

        foreach (var a in values)
        {
            var pa = ParityI128.FromInt128(a);
            Assert.Equal(unchecked(-a), ParityI128.Neg(pa).ToInt128());
            Assert.Equal(a << 13, ParityI128.Shl(pa, 13).ToInt128());
            Assert.Equal(a << 70, ParityI128.Shl(pa, 70).ToInt128());
            Assert.Equal(a >> 13, ParityI128.Shr(pa, 13).ToInt128());
            Assert.Equal(a >> 70, ParityI128.Shr(pa, 70).ToInt128());
            Assert.Equal(a >>> 13, ParityI128.Ushr(pa, 13).ToInt128());

            foreach (var b in values)
                VerifyInt128Pair(a, b);
        }
    }

    private static void VerifyInt128Pair(Int128 a, Int128 b)
    {
        var pa = ParityI128.FromInt128(a);
        var pb = ParityI128.FromInt128(b);
        Assert.Equal(unchecked(a + b), ParityI128.Add(pa, pb).ToInt128());
        Assert.Equal(unchecked(a - b), ParityI128.Sub(pa, pb).ToInt128());
        Assert.Equal(unchecked(a * b), ParityI128.Mul(pa, pb).ToInt128());
        Assert.Equal(a.CompareTo(b), ParityI128.Compare(pa, pb));
        if (b != 0 && !(a == Int128.MinValue && b == -1))
        {
            var err = 0;
            Assert.Equal(a / b, ParityI128.Div(pa, pb, ref err, 1, 2).ToInt128());
            Assert.Equal(a % b, ParityI128.Rem(pa, pb, ref err, 1, 2).ToInt128());
            Assert.Equal(0, err);
        }
    }

    private static void VerifyInt128CheckedOverflowParity()
    {
        var ovfErr = 0;
        _ = ParityI128.AddChecked(ParityI128.FromInt128(Int128.MaxValue), ParityI128.FromInt128(Int128.One), ref ovfErr, 9);
        Assert.Equal(9, ovfErr);

        ovfErr = 0;
        _ = ParityI128.Div(ParityI128.FromInt128(Int128.MinValue), ParityI128.FromInt128(-Int128.One), ref ovfErr, 8, 9);
        Assert.Equal(9, ovfErr);

        ovfErr = 0;
        _ = ParityI128.MulChecked(ParityI128.FromInt128(Int128.One << 64), ParityI128.FromInt128(Int128.One << 63), ref ovfErr, 9);
        Assert.Equal(9, ovfErr);
    }

    private static void VerifyUInt128ArithmeticParity()
    {
        UInt128[] values = [UInt128.Zero, UInt128.One, new UInt128(0x1234UL, 0xFEDCBA9876543210UL), UInt128.MaxValue];
        foreach (var a in values)
        {
            foreach (var b in values)
            {
                var pa = ParityU128.FromUInt128(a);
                var pb = ParityU128.FromUInt128(b);
                Assert.Equal(unchecked(a + b), ParityU128.Add(pa, pb).ToUInt128());
                Assert.Equal(unchecked(a - b), ParityU128.Sub(pa, pb).ToUInt128());
                Assert.Equal(unchecked(a * b), ParityU128.Mul(pa, pb).ToUInt128());
                if (b != 0)
                {
                    var err = 0;
                    Assert.Equal(a / b, ParityU128.Div(pa, pb, ref err, 1).ToUInt128());
                    Assert.Equal(a % b, ParityU128.Rem(pa, pb, ref err, 1).ToUInt128());
                    Assert.Equal(0, err);
                }
            }
        }

        var errOvf = 0;
        _ = ParityU128.MulChecked(ParityU128.FromUInt128(UInt128.One << 64), ParityU128.FromUInt128(UInt128.One << 64), ref errOvf, 5);
        Assert.Equal(5, errOvf);
    }

    private static void AssertComplexUnaryParity(Complex a)
    {
        var pa = new ParityComplex(a.Real, a.Imaginary);
        Assert.Equal(BitConverter.DoubleToInt64Bits(a.Magnitude), BitConverter.DoubleToInt64Bits(pa.Magnitude()));
        var conj = Complex.Conjugate(a);
        var pConj = pa.Conjugate();
        if (double.IsNaN(conj.Real)) Assert.True(double.IsNaN(pConj.Real));
        else Assert.Equal(BitConverter.DoubleToInt64Bits(conj.Real), BitConverter.DoubleToInt64Bits(pConj.Real));
        if (double.IsNaN(conj.Imaginary)) Assert.True(double.IsNaN(pConj.Imag));
        else Assert.Equal(BitConverter.DoubleToInt64Bits(conj.Imaginary), BitConverter.DoubleToInt64Bits(pConj.Imag));
    }

    private static void AssertComplexPairParity(Complex a, Complex b)
    {
        var pa = new ParityComplex(a.Real, a.Imaginary);
        var pb = new ParityComplex(b.Real, b.Imaginary);
        AssertComplexBitsEqual(a + b, ParityComplex.Add(pa, pb));
        AssertComplexBitsEqual(a - b, ParityComplex.Sub(pa, pb));
        AssertComplexBitsEqual(a * b, ParityComplex.Mul(pa, pb));
        AssertComplexBitsEqual(a / b, ParityComplex.Div(pa, pb));
    }

    private static void AssertComplexBitsEqual(Complex expected, ParityComplex actual)
    {
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected.Real), BitConverter.DoubleToInt64Bits(actual.Real));
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected.Imaginary), BitConverter.DoubleToInt64Bits(actual.Imag));
    }

    private static void VerifyBigIntUnary(BigInteger a)
    {
        var pa = ParityBigInt.FromBigInteger(a);
        Assert.Equal(a.Sign, pa.Sign);
        Assert.Equal(a.IsZero, pa.IsZero);
        Assert.Equal(a.IsOne, pa.IsOne);
        Assert.Equal(a.IsEven, pa.IsEven);
        Assert.Equal(BigInteger.Abs(a), pa.Abs().ToBigInteger());
        Assert.Equal(~a, pa.BitNot().ToBigInteger());
        Assert.Equal(a << 1, pa.ShiftLeft(1).ToBigInteger());
        Assert.Equal(a << 37, pa.ShiftLeft(37).ToBigInteger());
        Assert.Equal(a >> 1, pa.ShiftRight(1).ToBigInteger());
        Assert.Equal(a >> 37, pa.ShiftRight(37).ToBigInteger());
        Assert.Equal(a << int.MinValue, pa.ShiftLeft(int.MinValue).ToBigInteger());
    }

    private static void VerifyBigIntPair(BigInteger a, BigInteger b)
    {
        var pa = ParityBigInt.FromBigInteger(a);
        var pb = ParityBigInt.FromBigInteger(b);
        Assert.Equal(a.CompareTo(b), ParityBigInt.Compare(pa, pb));
        Assert.Equal(a + b, ParityBigInt.Add(pa, pb).ToBigInteger());
        Assert.Equal(a - b, ParityBigInt.Sub(pa, pb).ToBigInteger());
        Assert.Equal(a * b, ParityBigInt.Mul(pa, pb).ToBigInteger());
        Assert.Equal(a & b, ParityBigInt.Bitwise(pa, pb, 0).ToBigInteger());
        Assert.Equal(a | b, ParityBigInt.Bitwise(pa, pb, 1).ToBigInteger());
        Assert.Equal(a ^ b, ParityBigInt.Bitwise(pa, pb, 2).ToBigInteger());
        Assert.Equal(BigInteger.GreatestCommonDivisor(a, b), ParityBigInt.Gcd(pa, pb).ToBigInteger());
        if (!b.IsZero)
        {
            var err = 0;
            ParityBigInt.DivRem(pa, pb, out var q, out var r, ref err, 1);
            Assert.Equal(0, err);
            Assert.Equal(a / b, q.ToBigInteger());
            Assert.Equal(a % b, r.ToBigInteger());
        }
    }

    private static void AssertVec256Equal(Vector256<double> expected, ParityVec256Double actual)
    {
        for (var i = 0; i < 4; i++)
        {
            Assert.Equal(
                BitConverter.DoubleToInt64Bits(expected.GetElement(i)),
                BitConverter.DoubleToInt64Bits(actual.GetElement(i, out _)));
        }
    }

    private static void AssertDecimalBitsEqual(decimal expected, ParityDecimal actual)
    {
        Span<int> bits = stackalloc int[4];
        _ = decimal.GetBits(expected, bits);
        Assert.Equal(unchecked((uint)bits[0]), actual.Lo);
        Assert.Equal(unchecked((uint)bits[1]), actual.Mid);
        Assert.Equal(unchecked((uint)bits[2]), actual.Hi);
        Assert.Equal(unchecked((uint)bits[3]), actual.Flags);
    }

    [StructLayout(LayoutKind.Auto)]
    private struct ParityRandom
    {
        private readonly int[] seedArray;
        private int inext;
        private int inextp;

        private ParityRandom(int[] seedArray, int inext, int inextp)
        {
            this.seedArray = seedArray;
            this.inext = inext;
            this.inextp = inextp;
        }

        public static ParityRandom Seed(int seed)
        {
            var arr = new int[56];
            var subtraction = seed == int.MinValue ? int.MaxValue : Math.Abs(seed);
            var mj = unchecked(161803398 - subtraction);
            arr[55] = mj;
            var mk = 1;
            var ii = 0;
            for (var i = 1; i < 55; i++)
            {
                ii += 21;
                if (ii >= 55) ii -= 55;
                arr[ii] = mk;
                mk = unchecked(mj - mk);
                if (mk < 0) mk = unchecked(mk + int.MaxValue);
                mj = arr[ii];
            }
            for (var k = 1; k < 5; k++)
            {
                for (var i = 1; i < 56; i++)
                {
                    var n = i + 30;
                    if (n >= 55) n -= 55;
                    arr[i] = unchecked(arr[i] - arr[1 + n]);
                    if (arr[i] < 0) arr[i] = unchecked(arr[i] + int.MaxValue);
                }
            }
            return new ParityRandom(arr, 0, 21);
        }

        public int Next() => InternalSample();

        public int NextMax(int maxValue, ref int error, int errCode)
        {
            if (maxValue < 0)
            {
                if (error == 0) error = errCode;
                return 0;
            }
            return (int)(Sample() * maxValue);
        }

        public int NextRange(int minValue, int maxValue, ref int error, int errCode)
        {
            if (minValue > maxValue)
            {
                if (error == 0) error = errCode;
                return 0;
            }
            var range = (long)maxValue - minValue;
            return range <= int.MaxValue
                ? (int)(Sample() * range) + minValue
                : (int)((long)(SampleLargeRange() * range) + minValue);
        }

        public double NextDouble() => Sample();

        public float NextSingle()
        {
            while (true)
            {
                var f = (float)Sample();
                if (f < 1.0f) return f;
            }
        }

        public long NextInt64()
        {
            while (true)
            {
                var result = NextU64() >> 1;
                if (result != long.MaxValue) return (long)result;
            }
        }

        public long NextInt64Max(long maxValue, ref int error, int errCode)
        {
            if (maxValue < 0L)
            {
                if (error == 0) error = errCode;
                return 0L;
            }
            return NextInt64Range(0L, maxValue, ref error, errCode);
        }

        public long NextInt64Range(long minValue, long maxValue, ref int error, int errCode)
        {
            if (minValue > maxValue)
            {
                if (error == 0) error = errCode;
                return 0L;
            }
            var exclusiveRange = unchecked((ulong)(maxValue - minValue));
            if (exclusiveRange <= 1UL) return minValue;
            var bits = Log2Ceiling(exclusiveRange);
            var shift = 64 - bits;
            while (true)
            {
                var result = NextU64() >> shift;
                if (result < exclusiveRange) return unchecked((long)(result + (ulong)minValue));
            }
        }

        public void NextBytes(byte[] buffer)
        {
            foreach (ref var slot in buffer.AsSpan())
                slot = (byte)(InternalSample() & 0xff);
        }

        private int InternalSample()
        {
            var locInext = inext;
            var locInextp = inextp;
            if (++locInext >= 56) locInext = 1;
            if (++locInextp >= 56) locInextp = 1;
            var retVal = unchecked(seedArray[locInext] - seedArray[locInextp]);
            if (retVal == int.MaxValue) retVal--;
            if (retVal < 0) retVal = unchecked(retVal + int.MaxValue);
            seedArray[locInext] = retVal;
            inext = locInext;
            inextp = locInextp;
            return retVal;
        }

        private double Sample() => InternalSample() * BitConverter.UInt64BitsToDouble(0x3e00000000200000UL);

        private double SampleLargeRange()
        {
            var result = InternalSample();
            if ((InternalSample() % 2) == 0) result = -result;
            double d = result;
            d += 2147483646.0;
            d /= 4294967293.0;
            return d;
        }

        private ulong NextU64()
        {
            var lo = (ulong)(uint)(int)(Sample() * 4194304.0);
            var mid = (ulong)(uint)(int)(Sample() * 4194304.0);
            var hi = (ulong)(uint)(int)(Sample() * 1048576.0);
            return lo | (mid << 22) | (hi << 44);
        }

        private static int Log2Ceiling(ulong value)
        {
            if (value <= 1UL) return 0;
            var v = value - 1UL;
            var bits = 0;
            while (v != 0UL)
            {
                v >>= 1;
                bits++;
            }
            return bits;
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityDecimal(uint lo, uint mid, uint hi, uint flags)
    {
        public uint Lo { get; } = lo;
        public uint Mid { get; } = mid;
        public uint Hi { get; } = hi;
        public uint Flags { get; } = flags;

        private int Scale => (int)((Flags >> 16) & 0xffu);
        private bool IsNegative => (Flags & 0x80000000u) != 0u;
        private bool IsZero => (Lo | Mid | Hi) == 0u;

        public static ParityDecimal FromDecimal(decimal value)
        {
            Span<int> bits = stackalloc int[4];
            _ = decimal.GetBits(value, bits);
            return new ParityDecimal(unchecked((uint)bits[0]), unchecked((uint)bits[1]), unchecked((uint)bits[2]), unchecked((uint)bits[3]));
        }

        public static ParityDecimal FromInt32(int v) =>
            v < 0 ? Pack(unchecked(0u - (uint)v), 0u, 0u, 0, true) : Pack((uint)v, 0u, 0u, 0, false);

        public static ParityDecimal FromInt64(long v)
        {
            var neg = v < 0L;
            var mag = neg ? unchecked(0UL - (ulong)v) : (ulong)v;
            return Pack((uint)mag, (uint)(mag >> 32), 0u, 0, neg);
        }

        public static ParityDecimal Neg(ParityDecimal a) => new(a.Lo, a.Mid, a.Hi, a.Flags ^ 0x80000000u);

        public static int Compare(ParityDecimal a, ParityDecimal b)
        {
            if (a.IsZero && b.IsZero) return 0;
            if (a.IsZero) return b.IsNegative ? 1 : -1;
            if (b.IsZero) return a.IsNegative ? -1 : 1;
            if (a.IsNegative != b.IsNegative) return a.IsNegative ? -1 : 1;
            var ma = From96(a);
            var mb = From96(b);
            if (a.Scale < b.Scale) Scale10(ma, b.Scale - a.Scale);
            else if (b.Scale < a.Scale) Scale10(mb, a.Scale - b.Scale);
            var cmp = Cmp192(ma, mb);
            return a.IsNegative ? -cmp : cmp;
        }

        public static bool AreEqual(ParityDecimal a, ParityDecimal b) => Compare(a, b) == 0;
        public static ParityDecimal Add(ParityDecimal a, ParityDecimal b, ref int err, int ovfCode) => AddCore(a, b, false, ref err, ovfCode);
        public static ParityDecimal Sub(ParityDecimal a, ParityDecimal b, ref int err, int ovfCode) => AddCore(a, b, true, ref err, ovfCode);

        public static ParityDecimal Mul(ParityDecimal a, ParityDecimal b, ref int err, int ovfCode)
        {
            var scale = a.Scale + b.Scale;
            if ((a.Mid | a.Hi | b.Mid | b.Hi) == 0u)
            {
                if (scale > 47) return default;
            }
            else if (a.IsZero || b.IsZero)
            {
                return default;
            }
            uint[] aw = [a.Lo, a.Mid, a.Hi];
            uint[] bw = [b.Lo, b.Mid, b.Hi];
            var prod = new uint[6];
            for (var i = 0; i < 3; i++)
            {
                ulong carry = 0;
                for (var j = 0; j < 3; j++)
                {
                    var cur = prod[i + j] + ((ulong)aw[i] * bw[j]) + carry;
                    prod[i + j] = (uint)cur;
                    carry = cur >> 32;
                }
                prod[i + 3] = (uint)(prod[i + 3] + carry);
            }
            return Normalize192(prod, scale, a.IsNegative != b.IsNegative, ref err, ovfCode);
        }

        public static ParityDecimal Div(ParityDecimal a, ParityDecimal b, ref int err, int div0Code, int ovfCode)
        {
            if (b.IsZero)
                return Fail(ref err, div0Code);
            var neg = a.IsNegative != b.IsNegative;
            var scale = a.Scale - b.Scale;
            if (a.IsZero)
                return Pack(0u, 0u, 0u, scale > 0 ? scale : 0, neg);
            uint[] ma = [a.Lo, a.Mid, a.Hi];
            uint[] mb = [b.Lo, b.Mid, b.Hi];
            DivRem96(ma, mb, out var q, out var r);
            var hadRem = (r[0] | r[1] | r[2]) != 0u;
            uint[] div4 = [mb[0], mb[1], mb[2], 0u];
            while (scale < 0 || ((r[0] | r[1] | r[2]) != 0u && scale < 28))
            {
                if (!DivScaleStep(q, r, div4, ref scale, ref err, ovfCode))
                    return err != 0 ? default : PackRoundedDiv(q, r, div4, scale, neg, hadRem, ref err, ovfCode);
            }
            return PackRoundedDiv(q, r, div4, scale, neg, hadRem, ref err, ovfCode);
        }

        public static ParityDecimal Rem(ParityDecimal a, ParityDecimal b, ref int err, int div0Code)
        {
            if (b.IsZero)
                return Fail(ref err, div0Code);
            if (a.IsZero)
                return a;
            var s = Math.Max(a.Scale, b.Scale);
            var ma = From96(a);
            var mb = From96(b);
            if (a.Scale < s) Scale10(ma, s - a.Scale);
            if (b.Scale < s) Scale10(mb, s - b.Scale);
            if (Cmp192(ma, mb) < 0)
                return a;
            var rem = new uint[6];
            for (var bit = 191; bit >= 0; bit--)
            {
                for (var i = 5; i > 0; i--) rem[i] = (rem[i] << 1) | (rem[i - 1] >> 31);
                rem[0] = (rem[0] << 1) | ((ma[bit >> 5] >> (bit & 31)) & 1u);
                if (Cmp192(rem, mb) >= 0) rem = Sub192(rem, mb);
            }
            return Pack(rem[0], rem[1], rem[2], s, a.IsNegative);
        }

        public static ParityDecimal Truncate(ParityDecimal a)
        {
            if (a.Scale == 0) return a;
            var mag = From96(a);
            for (var i = 0; i < a.Scale; i++) _ = Div10(mag);
            return Pack(mag[0], mag[1], mag[2], 0, a.IsNegative);
        }

        public static ParityDecimal Floor(ParityDecimal a) => FloorOrCeiling(a, isFloor: true);
        public static ParityDecimal Ceiling(ParityDecimal a) => FloorOrCeiling(a, isFloor: false);

        public static ParityDecimal Round(ParityDecimal a, int decimals, int mode, ref int err, int argErr)
        {
            if (decimals < 0 || decimals > 28 || mode < 0 || mode > 4)
                return Fail(ref err, argErr);
            if (decimals >= a.Scale)
                return a;
            var drop = a.Scale - decimals;
            var mag = From96(a);
            var sticky = false;
            for (var i = 0; i < drop - 1; i++)
            {
                if (Div10(mag) != 0u) sticky = true;
            }
            var digit = Div10(mag);
            var lo = mag[0];
            var mid = mag[1];
            var hi = mag[2];
            if (ShouldRoundUp(mode, a.IsNegative, digit, sticky, lo))
                _ = Inc96(ref lo, ref mid, ref hi);
            return Pack(lo, mid, hi, decimals, a.IsNegative);
        }

        private static bool ShouldRoundUp(int mode, bool neg, uint digit, bool sticky, uint lo)
        {
            var hasFraction = digit != 0u || sticky;
            return mode switch
            {
                0 => digit > 5u || (digit == 5u && (sticky || (lo & 1u) != 0u)),
                1 => digit >= 5u,
                2 => false,
                3 => neg && hasFraction,
                _ => !neg && hasFraction
            };
        }

        public static int ToInt32(ParityDecimal a, ref int err, int ovfCode)
        {
            var t = Truncate(a);
            if (t.Hi != 0u || t.Mid != 0u || (!t.IsNegative && t.Lo > 0x7fffffffu) || (t.IsNegative && t.Lo > 0x80000000u))
            {
                if (err == 0) err = ovfCode;
                return 0;
            }
            return t.IsNegative ? unchecked((int)(0u - t.Lo)) : (int)t.Lo;
        }

        public static long ToInt64(ParityDecimal a, ref int err, int ovfCode)
        {
            var t = Truncate(a);
            var mag = ((ulong)t.Mid << 32) | t.Lo;
            if (t.Hi != 0u || (!t.IsNegative && mag > 0x7fffffffffffffffUL) || (t.IsNegative && mag > 0x8000000000000000UL))
            {
                if (err == 0) err = ovfCode;
                return 0L;
            }
            return t.IsNegative ? unchecked((long)(0UL - mag)) : (long)mag;
        }

        public static double ToDouble(ParityDecimal a)
        {
            if (a.IsZero) return a.IsNegative ? -0.0 : 0.0;
            ToBinaryFp(a, 53, out var q, out var e);
            var bits = (a.IsNegative ? 0x8000000000000000UL : 0UL) | ((ulong)(e + 1023) << 52) | (q & 0x000fffffffffffffUL);
            return BitConverter.UInt64BitsToDouble(bits);
        }

        public static float ToSingle(ParityDecimal a)
        {
            if (a.IsZero) return a.IsNegative ? -0.0f : 0.0f;
            ToBinaryFp(a, 24, out var q, out var e);
            var bits = (a.IsNegative ? 0x80000000u : 0u) | ((uint)(e + 127) << 23) | ((uint)q & 0x007fffffu);
            return BitConverter.UInt32BitsToSingle(bits);
        }

        public static ParityDecimal FromDouble(double value, ref int err, int ovfCode) =>
            FromFloatDigits(value, 15, ref err, ovfCode);

        public static ParityDecimal FromSingle(float value, ref int err, int ovfCode) =>
            FromFloatDigits(value, 7, ref err, ovfCode);

        private static void ToBinaryFp(ParityDecimal a, int prec, out ulong sigOut, out int expOut)
        {
            var m = From96(a);
            uint[] d = [1u, 0u, 0u, 0u, 0u, 0u];
            Scale10(d, a.Scale);
            var e = BitLen192(m) - BitLen192(d);
            if ((e >= 0 && Cmp192(m, Shl192(d, e)) < 0) || (e < 0 && Cmp192(Shl192(m, -e), d) < 0))
                e--;
            var shift = (prec - 1) - e;
            var num = shift >= 0 ? Shl192(m, shift) : m;
            var den = shift >= 0 ? d : Shl192(d, -shift);
            var curDen = Shl192(den, prec - 1);
            var q = 0UL;
            for (var bit = prec - 1; bit >= 0; bit--)
            {
                if (Cmp192(num, curDen) >= 0)
                {
                    num = Sub192(num, curDen);
                    q |= 1UL << bit;
                }
                Shr1U192(curDen);
            }
            var cmp = Cmp192(Shl192(num, 1), den);
            if (cmp > 0 || (cmp == 0 && (q & 1UL) != 0UL))
            {
                q++;
                if (q == (1UL << prec))
                {
                    q >>= 1;
                    e++;
                }
            }
            sigOut = q;
            expOut = e;
        }

        private static ParityDecimal FromFloatDigits(double value, int sigDigits, ref int err, int ovfCode)
        {
            var bits = BitConverter.DoubleToUInt64Bits(value);
            var neg = (bits & 0x8000000000000000UL) != 0UL;
            var rawExp = (int)((bits >> 52) & 0x7ffUL);
            if (rawExp == 2047) return Fail(ref err, ovfCode);
            if (rawExp == 0) return default;
            var unbiased = rawExp - 1023;
            if (unbiased >= 96) return Fail(ref err, ovfCode);
            if (unbiased < -95) return default;
            var mant = ExtractExactDigits(0x0010000000000000UL | (bits & 0x000fffffffffffffUL), unbiased, sigDigits, out var scale);
            if (mant == 0UL) return default;
            if (scale < 0)
            {
                uint[] m = [(uint)mant, (uint)(mant >> 32), 0u, 0u, 0u, 0u];
                Scale10(m, -scale);
                return (m[3] | m[4] | m[5]) != 0u ? Fail(ref err, ovfCode) : Pack(m[0], m[1], m[2], 0, neg);
            }
            return Pack((uint)mant, (uint)(mant >> 32), 0u, scale, neg);
        }

        private static ulong ExtractExactDigits(ulong sig, int unbiased, int sigDigits, out int scale)
        {
            var loU = sigDigits == 7 ? 1000000UL : 100000000000000UL;
            var hiU = sigDigits == 7 ? 10000000UL : 1000000000000000UL;
            var decExp = unbiased >= 0 ? (unbiased * 30103) / 100000 : -((((-unbiased) * 30103) + 99999) / 100000);
            scale = (sigDigits - 1) - decExp;
            BuildScaledU256(sig, unbiased - 52, loU, hiU, ref scale, out var num, out var den);
            var mant = DivRoundU256(num, den, sigDigits == 7 ? 24 : 50);
            if (mant == hiU)
            {
                mant = loU;
                scale--;
            }
            while (scale > 0 && (mant % 10UL) == 0UL)
            {
                mant /= 10UL;
                scale--;
            }
            return mant;
        }

        private static void BuildScaledU256(ulong sig, int e2, ulong loU, ulong hiU, ref int scale, out uint[] num, out uint[] den)
        {
            num = FromU64To256(sig);
            den = FromU64To256(1UL);
            if (e2 >= 0) num = Shl256(num, e2);
            else den = Shl256(den, -e2);
            if (scale > 28)
            {
                scale = 28;
                Scale10U256(num, 28);
            }
            else if (scale > 0)
            {
                Scale10U256(num, scale);
            }
            else if (scale < 0)
            {
                Scale10U256(den, -scale);
            }
            while (scale < 28 && Cmp256(num, MulU64To256(den, loU)) < 0)
            {
                Mul10U256(num);
                scale++;
            }
            while (Cmp256(num, MulU64To256(den, hiU)) >= 0)
            {
                Mul10U256(den);
                scale--;
            }
        }

        private static ulong DivRoundU256(uint[] num, uint[] den, int maxBit)
        {
            var curDen = Shl256(den, maxBit - 1);
            var q = 0UL;
            for (var bit = maxBit - 1; bit >= 0; bit--)
            {
                if (Cmp256(num, curDen) >= 0)
                {
                    num = Sub256(num, curDen);
                    q |= 1UL << bit;
                }
                Shr1U256(curDen);
            }
            var cmp = Cmp256(Shl256(num, 1), den);
            if (cmp > 0 || (cmp == 0 && (q & 1UL) != 0UL))
                q++;
            return q;
        }

        private static ParityDecimal AddCore(ParityDecimal a, ParityDecimal b, bool sub, ref int err, int ovfCode)
        {
            var na = a.IsNegative;
            var nb = b.IsNegative ^ sub;
            var s = Math.Max(a.Scale, b.Scale);
            var ma = From96(a);
            var mb = From96(b);
            if (a.Scale < s) Scale10(ma, s - a.Scale);
            if (b.Scale < s) Scale10(mb, s - b.Scale);
            if (na == nb) return Normalize192(Add192(ma, mb), s, na, ref err, ovfCode);
            var cmp = Cmp192(ma, mb);
            if (cmp == 0)
            {
                var zeroNeg = a.Scale == b.Scale
                    ? na
                    : (a.Scale < b.Scale ? (a.IsZero ? nb : na) : (b.IsZero ? na : nb));
                return Pack(0u, 0u, 0u, s, zeroNeg);
            }
            return cmp > 0
                ? Normalize192(Sub192(ma, mb), s, na, ref err, ovfCode)
                : Normalize192(Sub192(mb, ma), s, nb, ref err, ovfCode);
        }

        private static ParityDecimal FloorOrCeiling(ParityDecimal a, bool isFloor)
        {
            if (a.Scale == 0) return a;
            var mag = From96(a);
            var hasRem = false;
            for (var i = 0; i < a.Scale; i++)
            {
                if (Div10(mag) != 0u) hasRem = true;
            }
            var lo = mag[0];
            var mid = mag[1];
            var hi = mag[2];
            if (hasRem && (isFloor ? a.IsNegative : !a.IsNegative)) _ = Inc96(ref lo, ref mid, ref hi);
            return Pack(lo, mid, hi, 0, a.IsNegative);
        }

        private static ParityDecimal Normalize192(uint[] mag, int scale, bool negative, ref int err, int ovfCode)
        {
            var sticky = false;
            var lastDigit = 0u;
            var rounded = false;
            while ((mag[3] | mag[4] | mag[5]) != 0u || scale > 28)
            {
                if (scale == 0) return Fail(ref err, ovfCode);
                if (rounded && lastDigit != 0u) sticky = true;
                lastDigit = Div10(mag);
                rounded = true;
                scale--;
            }
            var lo = mag[0];
            var mid = mag[1];
            var hi = mag[2];
            if (rounded && (lastDigit > 5u || (lastDigit == 5u && (sticky || (lo & 1u) != 0u))))
            {
                if (Inc96(ref lo, ref mid, ref hi))
                {
                    if (scale == 0) return Fail(ref err, ovfCode);
                    return Pack(0x9999999Au, 0x99999999u, 0x19999999u, scale - 1, negative);
                }
            }
            return Pack(lo, mid, hi, scale, negative);
        }

        private static bool DivScaleStep(uint[] q, uint[] r, uint[] div4, ref int scale, ref int err, int ovfCode)
        {
            var r10 = MulU96By10(r);
            var digit = DivNextDigit(r10, div4, out var nextR);
            var nq = new uint[3];
            ulong qc = digit;
            for (var i = 0; i < 3; i++)
            {
                var cur = (q[i] * 10UL) + qc;
                nq[i] = (uint)cur;
                qc = cur >> 32;
            }
            if (qc != 0UL)
            {
                if (scale < 0 && err == 0) err = ovfCode;
                return false;
            }
            q[0] = nq[0];
            q[1] = nq[1];
            q[2] = nq[2];
            r[0] = nextR[0];
            r[1] = nextR[1];
            r[2] = nextR[2];
            scale++;
            return true;
        }

        private static uint[] MulU96By10(uint[] r)
        {
            var r10 = new uint[4];
            ulong carry = 0;
            for (var i = 0; i < 3; i++)
            {
                var cur = (r[i] * 10UL) + carry;
                r10[i] = (uint)cur;
                carry = cur >> 32;
            }
            r10[3] = (uint)carry;
            return r10;
        }

        private static uint DivNextDigit(uint[] r10, uint[] div4, out uint[] nextR)
        {
            var digit = 0u;
            nextR = new uint[4];
            for (var bit = 99; bit >= 0; bit--)
            {
                Shl1U128(nextR);
                nextR[0] |= (r10[bit >> 5] >> (bit & 31)) & 1u;
                if (GeU128(nextR, div4))
                {
                    SubU128(nextR, div4);
                    digit |= 1u << (bit & 31);
                }
            }
            return digit;
        }

        private static ParityDecimal PackRoundedDiv(uint[] q, uint[] r, uint[] div4, int scale, bool neg, bool hadRem, ref int err, int ovfCode)
        {
            if ((r[0] | r[1] | r[2]) != 0u)
            {
                uint[] r2 = [r[0], r[1], r[2], 0u];
                Shl1U128(r2);
                var cmp = CompareU128(r2, div4);
                if (cmp > 0 || (cmp == 0 && (q[0] & 1u) != 0u))
                {
                    if (Inc96(ref q[0], ref q[1], ref q[2]))
                    {
                        if (scale == 0) return Fail(ref err, ovfCode);
                        q[0] = 0x9999999Au;
                        q[1] = 0x99999999u;
                        q[2] = 0x19999999u;
                        scale--;
                    }
                }
            }
            if (hadRem)
                UnscaleU96(q, ref scale);
            return Pack(q[0], q[1], q[2], scale, neg);
        }

        private static void UnscaleU96(uint[] q, ref int scale)
        {
            while (scale > 0)
            {
                ulong rem10 = 0;
                uint[] tq = [q[0], q[1], q[2]];
                for (var i = 2; i >= 0; i--)
                {
                    var cur = (rem10 << 32) | tq[i];
                    tq[i] = (uint)(cur / 10UL);
                    rem10 = cur % 10UL;
                }
                if (rem10 != 0UL) break;
                q[0] = tq[0];
                q[1] = tq[1];
                q[2] = tq[2];
                scale--;
            }
        }

        private static ParityDecimal Fail(ref int err, int code)
        {
            if (err == 0) err = code;
            return default;
        }

        private static ParityDecimal Pack(uint lo, uint mid, uint hi, int scale, bool negative) =>
            new(lo, mid, hi, ((uint)scale << 16) | (negative ? 0x80000000u : 0u));

        private static uint[] From96(ParityDecimal d) => [d.Lo, d.Mid, d.Hi, 0u, 0u, 0u];

        private static void Scale10(uint[] a, int count)
        {
            for (var k = 0; k < count; k++)
            {
                ulong carry = 0;
                foreach (ref var limb in a.AsSpan(0, 6))
                {
                    var cur = (limb * 10UL) + carry;
                    limb = (uint)cur;
                    carry = cur >> 32;
                }
            }
        }

        private static uint Div10(uint[] a)
        {
            ulong rem = 0;
            for (var i = 5; i >= 0; i--)
            {
                var cur = (rem << 32) | a[i];
                a[i] = (uint)(cur / 10UL);
                rem = cur % 10UL;
            }
            return (uint)rem;
        }

        private static int Cmp192(uint[] a, uint[] b)
        {
            for (var i = 5; i >= 0; i--)
            {
                if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
            }
            return 0;
        }

        private static int CompareU128(uint[] a, uint[] b)
        {
            for (var i = 3; i >= 0; i--)
            {
                if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
            }
            return 0;
        }

        private static uint[] Add192(uint[] a, uint[] b)
        {
            var r = new uint[6];
            ulong carry = 0;
            for (var i = 0; i < 6; i++)
            {
                var cur = (ulong)a[i] + b[i] + carry;
                r[i] = (uint)cur;
                carry = cur >> 32;
            }
            return r;
        }

        private static uint[] Sub192(uint[] a, uint[] b)
        {
            var r = new uint[6];
            ulong borrow = 0;
            for (var i = 0; i < 6; i++)
            {
                ulong ai = a[i];
                var bi = b[i] + borrow;
                if (ai >= bi)
                {
                    r[i] = (uint)(ai - bi);
                    borrow = 0;
                }
                else
                {
                    r[i] = (uint)((1UL << 32) + ai - bi);
                    borrow = 1;
                }
            }
            return r;
        }

        private static bool Inc96(ref uint lo, ref uint mid, ref uint hi)
        {
            if (++lo != 0u) return false;
            if (++mid != 0u) return false;
            return ++hi == 0u;
        }

        private static void Shl1U128(uint[] w)
        {
            w[3] = (w[3] << 1) | (w[2] >> 31);
            w[2] = (w[2] << 1) | (w[1] >> 31);
            w[1] = (w[1] << 1) | (w[0] >> 31);
            w[0] <<= 1;
        }

        private static bool GeU128(uint[] a, uint[] b) => CompareU128(a, b) >= 0;

        private static void SubU128(uint[] a, uint[] b)
        {
            ulong borrow = 0;
            for (var i = 0; i < 4; i++)
            {
                ulong ai = a[i];
                var bi = b[i] + borrow;
                if (ai >= bi)
                {
                    a[i] = (uint)(ai - bi);
                    borrow = 0;
                }
                else
                {
                    a[i] = (uint)((1UL << 32) + ai - bi);
                    borrow = 1;
                }
            }
        }

        private static int BitLen192(uint[] a)
        {
            for (var i = 5; i >= 0; i--)
            {
                if (a[i] != 0u)
                {
                    var v = a[i];
                    var b = 0;
                    while (v != 0u)
                    {
                        v >>= 1;
                        b++;
                    }
                    return (i * 32) + b;
                }
            }
            return 0;
        }

        private static uint[] Shl192(uint[] a, int shift)
        {
            if (shift <= 0) return (uint[])a.Clone();
            var r = new uint[6];
            var ws = shift >> 5;
            var bs = shift & 31;
            for (var i = 0; i < 6 && i + ws < 6; i++)
            {
                r[i + ws] |= a[i] << bs;
                if (bs != 0 && i + ws + 1 < 6) r[i + ws + 1] |= a[i] >> (32 - bs);
            }
            return r;
        }

        private static void Shr1U192(uint[] a)
        {
            for (var i = 0; i < 5; i++) a[i] = (a[i] >> 1) | (a[i + 1] << 31);
            a[5] >>= 1;
        }

        private static uint[] FromU64To256(ulong v) => [(uint)v, (uint)(v >> 32), 0u, 0u, 0u, 0u, 0u, 0u];

        private static uint[] Shl256(uint[] a, int shift)
        {
            if (shift <= 0) return (uint[])a.Clone();
            var r = new uint[8];
            var ws = shift >> 5;
            var bs = shift & 31;
            for (var i = 0; i < 8 && i + ws < 8; i++)
            {
                r[i + ws] |= a[i] << bs;
                if (bs != 0 && i + ws + 1 < 8) r[i + ws + 1] |= a[i] >> (32 - bs);
            }
            return r;
        }

        private static void Shr1U256(uint[] a)
        {
            for (var i = 0; i < 7; i++) a[i] = (a[i] >> 1) | (a[i + 1] << 31);
            a[7] >>= 1;
        }

        private static void Mul10U256(uint[] a)
        {
            ulong carry = 0;
            foreach (ref var limb in a.AsSpan(0, 8))
            {
                var cur = (limb * 10UL) + carry;
                limb = (uint)cur;
                carry = cur >> 32;
            }
        }

        private static void Scale10U256(uint[] a, int count)
        {
            for (var i = 0; i < count; i++) Mul10U256(a);
        }

        private static uint[] MulU64To256(uint[] a, ulong factor)
        {
            var r = new uint[8];
            var f0 = factor & 0xffffffffUL;
            var f1 = factor >> 32;
            ulong carry = 0;
            for (var i = 0; i < 8; i++)
            {
                var cur = (a[i] * f0) + carry;
                r[i] = (uint)cur;
                carry = cur >> 32;
            }
            if (f1 != 0UL)
            {
                carry = 0;
                for (var i = 0; i < 7; i++)
                {
                    var cur = r[i + 1] + (a[i] * f1) + carry;
                    r[i + 1] = (uint)cur;
                    carry = cur >> 32;
                }
            }
            return r;
        }

        private static int Cmp256(uint[] a, uint[] b)
        {
            for (var i = 7; i >= 0; i--)
            {
                if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
            }
            return 0;
        }

        private static uint[] Sub256(uint[] a, uint[] b)
        {
            var r = new uint[8];
            ulong borrow = 0;
            for (var i = 0; i < 8; i++)
            {
                ulong ai = a[i];
                var bi = b[i] + borrow;
                if (ai >= bi)
                {
                    r[i] = (uint)(ai - bi);
                    borrow = 0;
                }
                else
                {
                    r[i] = (uint)((1UL << 32) + ai - bi);
                    borrow = 1;
                }
            }
            return r;
        }

        private static void DivRem96(uint[] a, uint[] b, out uint[] q, out uint[] r)
        {
            q = new uint[3];
            var rem = new uint[4];
            uint[] div = [b[0], b[1], b[2], 0u];
            for (var bit = 95; bit >= 0; bit--)
            {
                Shl1U128(rem);
                rem[0] |= (a[bit >> 5] >> (bit & 31)) & 1u;
                if (GeU128(rem, div))
                {
                    SubU128(rem, div);
                    q[bit >> 5] |= 1u << (bit & 31);
                }
            }
            r = [rem[0], rem[1], rem[2]];
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityHalf(ushort bits)
    {
        public ushort Bits { get; } = bits;
        public static bool IsNaN(ParityHalf h) => (h.Bits & 0x7fffu) > 0x7c00u;

        public static float ToSingle(ParityHalf h)
        {
            uint bits = h.Bits;
            var sign = (bits & 0x8000u) << 16;
            var exp = (bits >> 10) & 0x1fu;
            var frac = bits & 0x03ffu;
            if (exp == 0u)
                return SubnormalOrZeroToSingle(sign, frac);
            if (exp == 31u)
                return BitConverter.UInt32BitsToSingle(frac == 0u ? (sign | 0x7f800000u) : (sign | 0x7fc00000u | (frac << 13)));
            return BitConverter.UInt32BitsToSingle(sign | ((exp + 112u) << 23) | (frac << 13));
        }

        public static ParityHalf FromSingle(float value)
        {
            var bits = BitConverter.SingleToUInt32Bits(value);
            var sign = (ushort)((bits >> 16) & 0x8000u);
            var exp = (int)((bits >> 23) & 0xffu);
            var frac = bits & 0x007fffffu;
            if (exp == 255) return new ParityHalf(frac == 0u ? (ushort)(sign | 0x7c00u) : (ushort)(sign | 0x7e00u | (ushort)(frac >> 13)));
            var unbiased = exp - 127;
            if (unbiased > 15) return new ParityHalf((ushort)(sign | 0x7c00u));
            if (unbiased < -25) return new ParityHalf(sign);
            if (unbiased < -14) return FromSingleSubnormal(sign, unbiased, frac);
            var hExp = (uint)(unbiased + 15);
            var qn = frac >> 13;
            var remN = frac & 0x1fffu;
            if (remN > 0x1000u || (remN == 0x1000u && (qn & 1u) != 0u))
            {
                qn++;
                if (qn == 0x0400u)
                {
                    qn = 0u;
                    hExp++;
                }
            }
            return new ParityHalf((ushort)(sign | (ushort)((hExp << 10) | qn)));
        }

        public static ParityHalf FromDouble(double value)
        {
            var bits = BitConverter.DoubleToUInt64Bits(value);
            var sign = (ushort)((bits >> 48) & 0x8000UL);
            var exp = (int)((bits >> 52) & 0x7ffUL);
            var frac = bits & 0x000fffffffffffffUL;
            if (exp == 2047) return new ParityHalf(frac == 0UL ? (ushort)(sign | 0x7c00u) : (ushort)(sign | 0x7e00u | (ushort)(frac >> 42)));
            var unbiased = exp - 1023;
            if (unbiased > 15) return new ParityHalf((ushort)(sign | 0x7c00u));
            if (unbiased < -25) return new ParityHalf(sign);
            if (unbiased < -14) return FromDoubleSubnormal(sign, unbiased, frac);
            var hExp = (uint)(unbiased + 15);
            var qn = (uint)(frac >> 42);
            var remN = frac & 0x000003ffffffffffUL;
            if (remN > 0x0000020000000000UL || (remN == 0x0000020000000000UL && (qn & 1u) != 0u))
            {
                qn++;
                if (qn == 0x0400u)
                {
                    qn = 0u;
                    hExp++;
                }
            }
            return new ParityHalf((ushort)(sign | (ushort)((hExp << 10) | qn)));
        }

        public static ParityHalf Add(ParityHalf a, ParityHalf b) => FromSingle(ToSingle(a) + ToSingle(b));
        public static ParityHalf Sub(ParityHalf a, ParityHalf b) => FromSingle(ToSingle(a) - ToSingle(b));
        public static ParityHalf Mul(ParityHalf a, ParityHalf b) => FromSingle(ToSingle(a) * ToSingle(b));
        public static ParityHalf Div(ParityHalf a, ParityHalf b) => FromSingle(ToSingle(a) / ToSingle(b));
        public static ParityHalf Sqrt(ParityHalf a) => FromSingle(MathF.Sqrt(ToSingle(a)));

        private static float SubnormalOrZeroToSingle(uint sign, uint frac)
        {
            if (frac == 0u) return BitConverter.UInt32BitsToSingle(sign);
            var e = 113;
            while ((frac & 0x0400u) == 0u)
            {
                frac <<= 1;
                e--;
            }
            frac &= 0x03ffu;
            return BitConverter.UInt32BitsToSingle(sign | ((uint)e << 23) | (frac << 13));
        }

        private static ParityHalf FromSingleSubnormal(ushort sign, int unbiased, uint frac)
        {
            var sig = 0x00800000u | frac;
            var shift = (-14 - unbiased) + 13;
            var q = sig >> shift;
            var rem = sig & ((1u << shift) - 1u);
            var halfBit = 1u << (shift - 1);
            if (rem > halfBit || (rem == halfBit && (q & 1u) != 0u)) q++;
            return new ParityHalf((ushort)(sign | (ushort)q));
        }

        private static ParityHalf FromDoubleSubnormal(ushort sign, int unbiased, ulong frac)
        {
            var sig = 0x0010000000000000UL | frac;
            var shift = (-14 - unbiased) + 42;
            var q = (uint)(sig >> shift);
            var rem = sig & ((1UL << shift) - 1UL);
            var halfBit = 1UL << (shift - 1);
            if (rem > halfBit || (rem == halfBit && (q & 1u) != 0u)) q++;
            return new ParityHalf((ushort)(sign | (ushort)q));
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityU128(ulong hi, ulong lo)
    {
        public ulong Hi { get; } = hi;
        public ulong Lo { get; } = lo;

        public static ParityU128 FromUInt128(UInt128 v) => new(unchecked((ulong)(v >> 64)), unchecked((ulong)v));
        public UInt128 ToUInt128() => new(Hi, Lo);
        public static bool Lt(ParityU128 a, ParityU128 b) => a.Hi < b.Hi || (a.Hi == b.Hi && a.Lo < b.Lo);
        public static bool Ge(ParityU128 a, ParityU128 b) => !Lt(a, b);

        public static ParityU128 Add(ParityU128 a, ParityU128 b)
        {
            var lo = unchecked(a.Lo + b.Lo);
            return new ParityU128(unchecked(a.Hi + b.Hi + (lo < a.Lo ? 1UL : 0UL)), lo);
        }

        public static ParityU128 Sub(ParityU128 a, ParityU128 b)
        {
            var lo = unchecked(a.Lo - b.Lo);
            return new ParityU128(unchecked(a.Hi - b.Hi - (a.Lo < b.Lo ? 1UL : 0UL)), lo);
        }

        public static ParityU128 Mul64(ulong a, ulong b)
        {
            var a0 = a & 0xffffffffUL;
            var a1 = a >> 32;
            var b0 = b & 0xffffffffUL;
            var b1 = b >> 32;
            var p00 = a0 * b0;
            var p01 = a0 * b1;
            var p10 = a1 * b0;
            var p11 = a1 * b1;
            var mid = (p00 >> 32) + (p01 & 0xffffffffUL) + (p10 & 0xffffffffUL);
            return new ParityU128(p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (p00 & 0xffffffffUL) | (mid << 32));
        }

        public static void MulFull(ParityU128 a, ParityU128 b, out ParityU128 hiOut, out ParityU128 loOut)
        {
            var p00 = Mul64(a.Lo, b.Lo);
            var p01 = Mul64(a.Lo, b.Hi);
            var p10 = Mul64(a.Hi, b.Lo);
            var p11 = Mul64(a.Hi, b.Hi);
            ulong c1 = 0;
            var s1 = unchecked(p00.Hi + p01.Lo);
            if (s1 < p00.Hi) c1++;
            var s2 = unchecked(s1 + p10.Lo);
            if (s2 < s1) c1++;
            loOut = new ParityU128(s2, p00.Lo);
            ulong c2 = 0;
            var h1 = unchecked(p11.Lo + p01.Hi);
            if (h1 < p11.Lo) c2++;
            var h2 = unchecked(h1 + p10.Hi);
            if (h2 < h1) c2++;
            var h3 = unchecked(h2 + c1);
            if (h3 < h2) c2++;
            hiOut = new ParityU128(unchecked(p11.Hi + c2), h3);
        }

        public static ParityU128 Mul(ParityU128 a, ParityU128 b)
        {
            var p00 = Mul64(a.Lo, b.Lo);
            return new ParityU128(unchecked(p00.Hi + (a.Lo * b.Hi) + (a.Hi * b.Lo)), p00.Lo);
        }

        public static ParityU128 MulChecked(ParityU128 a, ParityU128 b, ref int err, int ovfCode)
        {
            MulFull(a, b, out var hi, out var lo);
            if (hi.Hi != 0UL || hi.Lo != 0UL)
            {
                if (err == 0) err = ovfCode;
                return default;
            }
            return lo;
        }

        public static ParityU128 Shl(ParityU128 a, int shift)
        {
            var s = (uint)shift & 127u;
            if (s == 0u) return a;
            if (s >= 64u) return new ParityU128(a.Lo << (int)(s - 64u), 0UL);
            return new ParityU128((a.Hi << (int)s) | (a.Lo >> (int)(64u - s)), a.Lo << (int)s);
        }

        public static ParityU128 Shr(ParityU128 a, int shift)
        {
            var s = (uint)shift & 127u;
            if (s == 0u) return a;
            if (s >= 64u) return new ParityU128(0UL, a.Hi >> (int)(s - 64u));
            return new ParityU128(a.Hi >> (int)s, (a.Lo >> (int)s) | (a.Hi << (int)(64u - s)));
        }

        public static void DivRem(ParityU128 a, ParityU128 b, out ParityU128 q, out ParityU128 r, ref int err, int div0Code)
        {
            if (b.Hi == 0UL && b.Lo == 0UL)
            {
                if (err == 0) err = div0Code;
                q = default;
                r = default;
                return;
            }
            ulong qh = 0;
            ulong ql = 0;
            ParityU128 rem = default;
            for (var bit = 127; bit >= 0; bit--)
            {
                rem = Shl(rem, 1);
                var ab = bit >= 64 ? ((a.Hi >> (bit - 64)) & 1UL) : ((a.Lo >> bit) & 1UL);
                rem = new ParityU128(rem.Hi, rem.Lo | ab);
                if (Ge(rem, b))
                {
                    rem = Sub(rem, b);
                    if (bit >= 64) qh |= 1UL << (bit - 64);
                    else ql |= 1UL << bit;
                }
            }
            q = new ParityU128(qh, ql);
            r = rem;
        }

        public static ParityU128 Div(ParityU128 a, ParityU128 b, ref int err, int div0Code)
        {
            DivRem(a, b, out var q, out _, ref err, div0Code);
            return q;
        }

        public static ParityU128 Rem(ParityU128 a, ParityU128 b, ref int err, int div0Code)
        {
            DivRem(a, b, out _, out var r, ref err, div0Code);
            return r;
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityI128(long hi, ulong lo)
    {
        public long Hi { get; } = hi;
        public ulong Lo { get; } = lo;

        public static ParityI128 FromInt128(Int128 v) => new(unchecked((long)(v >> 64)), unchecked((ulong)v));
        public Int128 ToInt128() => new(unchecked((ulong)Hi), Lo);
        private ParityU128 AsU128() => new(unchecked((ulong)Hi), Lo);
        private static ParityI128 FromU128(ParityU128 v) => new(unchecked((long)v.Hi), v.Lo);
        public static int Compare(ParityI128 a, ParityI128 b) => a.Hi != b.Hi ? (a.Hi < b.Hi ? -1 : 1) : (a.Lo < b.Lo ? -1 : (a.Lo > b.Lo ? 1 : 0));

        public static ParityI128 Add(ParityI128 a, ParityI128 b) => FromU128(ParityU128.Add(a.AsU128(), b.AsU128()));
        public static ParityI128 Sub(ParityI128 a, ParityI128 b) => FromU128(ParityU128.Sub(a.AsU128(), b.AsU128()));
        public static ParityI128 Mul(ParityI128 a, ParityI128 b) => FromU128(ParityU128.Mul(a.AsU128(), b.AsU128()));
        public static ParityI128 Neg(ParityI128 a) => FromU128(ParityU128.Sub(default, a.AsU128()));
        public static ParityI128 Shl(ParityI128 a, int shift) => FromU128(ParityU128.Shl(a.AsU128(), shift));
        public static ParityI128 Ushr(ParityI128 a, int shift) => FromU128(ParityU128.Shr(a.AsU128(), shift));

        public static ParityI128 Shr(ParityI128 a, int shift)
        {
            var s = (uint)shift & 127u;
            if (s == 0u) return a;
            if (s >= 64u) return new ParityI128(a.Hi < 0L ? -1L : 0L, unchecked((ulong)(a.Hi >> (int)(s - 64u))));
            return new ParityI128(a.Hi >> (int)s, (a.Lo >> (int)s) | (unchecked((ulong)a.Hi) << (int)(64u - s)));
        }

        public static ParityI128 AddChecked(ParityI128 a, ParityI128 b, ref int err, int ovfCode)
        {
            var r = Add(a, b);
            if ((a.Hi < 0L) == (b.Hi < 0L) && (r.Hi < 0L) != (a.Hi < 0L))
                return Fail(ref err, ovfCode);
            return r;
        }

        public static ParityI128 MulChecked(ParityI128 a, ParityI128 b, ref int err, int ovfCode)
        {
            if ((a.Hi == 0L && a.Lo == 0UL) || (b.Hi == 0L && b.Lo == 0UL)) return default;
            var neg = (a.Hi < 0L) != (b.Hi < 0L);
            var ua = (a.Hi < 0L ? Neg(a) : a).AsU128();
            var ub = (b.Hi < 0L ? Neg(b) : b).AsU128();
            ParityU128.MulFull(ua, ub, out var hi, out var lo);
            if (hi.Hi != 0UL || hi.Lo != 0UL) return Fail(ref err, ovfCode);
            if (!neg)
                return lo.Hi >= 0x8000000000000000UL ? Fail(ref err, ovfCode) : new ParityI128((long)lo.Hi, lo.Lo);
            if (lo.Hi > 0x8000000000000000UL || (lo.Hi == 0x8000000000000000UL && lo.Lo != 0UL))
                return Fail(ref err, ovfCode);
            return Neg(FromU128(lo));
        }

        public static ParityI128 Div(ParityI128 a, ParityI128 b, ref int err, int div0Code, int ovfCode)
        {
            if (b.Hi == 0L && b.Lo == 0UL) return Fail(ref err, div0Code);
            if (a.Hi == long.MinValue && a.Lo == 0UL && b.Hi == -1L && b.Lo == ulong.MaxValue) return Fail(ref err, ovfCode);
            var na = a.Hi < 0L;
            var nb = b.Hi < 0L;
            var q = ParityU128.Div((na ? Neg(a) : a).AsU128(), (nb ? Neg(b) : b).AsU128(), ref err, div0Code);
            return na != nb ? Neg(FromU128(q)) : FromU128(q);
        }

        public static ParityI128 Rem(ParityI128 a, ParityI128 b, ref int err, int div0Code, int ovfCode)
        {
            if (b.Hi == 0L && b.Lo == 0UL) return Fail(ref err, div0Code);
            if (a.Hi == long.MinValue && a.Lo == 0UL && b.Hi == -1L && b.Lo == ulong.MaxValue) return Fail(ref err, ovfCode);
            var na = a.Hi < 0L;
            var nb = b.Hi < 0L;
            var r = ParityU128.Rem((na ? Neg(a) : a).AsU128(), (nb ? Neg(b) : b).AsU128(), ref err, div0Code);
            return na ? Neg(FromU128(r)) : FromU128(r);
        }

        private static ParityI128 Fail(ref int err, int code)
        {
            if (err == 0) err = code;
            return default;
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityComplex(double real, double imag)
    {
        public double Real { get; } = real;
        public double Imag { get; } = imag;
        public ParityComplex Conjugate() => new(Real, -Imag);
        public static ParityComplex Add(ParityComplex a, ParityComplex b) => new(a.Real + b.Real, a.Imag + b.Imag);
        public static ParityComplex Sub(ParityComplex a, ParityComplex b) => new(a.Real - b.Real, a.Imag - b.Imag);
        public static ParityComplex Mul(ParityComplex a, ParityComplex b) => new((a.Real * b.Real) - (a.Imag * b.Imag), (a.Imag * b.Real) + (a.Real * b.Imag));

        public static ParityComplex Div(ParityComplex left, ParityComplex right)
        {
            var a = left.Real;
            var b = left.Imag;
            var c = right.Real;
            var d = right.Imag;
            if (Math.Abs(d) < Math.Abs(c))
            {
                var doc = d / c;
                var denom = c + (d * doc);
                return new ParityComplex((a + (b * doc)) / denom, (b - (a * doc)) / denom);
            }
            var cod = c / d;
            var denom2 = d + (c * cod);
            return new ParityComplex((b + (a * cod)) / denom2, (-a + (b * cod)) / denom2);
        }

        public double Magnitude()
        {
            var a = Math.Abs(Real);
            var b = Math.Abs(Imag);
            if (double.IsInfinity(a) || double.IsInfinity(b)) return double.PositiveInfinity;
            if (double.IsNaN(a) || double.IsNaN(b)) return a + b;
            var smallV = a < b ? a : b;
            var largeV = a < b ? b : a;
            if (smallV == 0.0) return largeV;
            var ratio = smallV / largeV;
            return largeV * Math.Sqrt(1.0 + (ratio * ratio));
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityBigInt(uint[] limbs, int length, int sign)
    {
        private static readonly uint[] OneLimb = [1u];
        private readonly uint[] limbs = limbs;
        public int Length { get; } = length;
        public int Sign { get; } = sign;
        public bool IsZero => Sign == 0;
        public bool IsOne => Sign == 1 && Length == 1 && limbs[0] == 1u;
        public bool IsEven => Sign == 0 || (limbs[0] & 1u) == 0u;
        public ParityBigInt Abs() => new(limbs, Length, Sign < 0 ? 1 : Sign);
        public ParityBigInt Neg() => new(limbs, Length, -Sign);

        public static ParityBigInt FromBigInteger(BigInteger value)
        {
            if (value.IsZero) return new ParityBigInt([], 0, 0);
            var bytes = BigInteger.Abs(value).ToByteArray(isUnsigned: true, isBigEndian: false);
            var len = (bytes.Length + 3) / 4;
            var arr = new uint[len];
            for (var i = 0; i < bytes.Length; i++) arr[i >> 2] |= (uint)bytes[i] << ((i & 3) * 8);
            return Normalize(arr, len, value.Sign);
        }

        public BigInteger ToBigInteger()
        {
            if (Sign == 0) return BigInteger.Zero;
            var bytes = new byte[Length * 4];
            for (var i = 0; i < Length; i++)
            {
                bytes[i * 4] = (byte)limbs[i];
                bytes[(i * 4) + 1] = (byte)(limbs[i] >> 8);
                bytes[(i * 4) + 2] = (byte)(limbs[i] >> 16);
                bytes[(i * 4) + 3] = (byte)(limbs[i] >> 24);
            }
            var mag = new BigInteger(bytes, isUnsigned: true, isBigEndian: false);
            return Sign < 0 ? -mag : mag;
        }

        public static int Compare(ParityBigInt a, ParityBigInt b)
        {
            if (a.Sign != b.Sign) return a.Sign < b.Sign ? -1 : 1;
            if (a.Sign == 0) return 0;
            var cmp = CmpMag(a, b);
            return a.Sign < 0 ? -cmp : cmp;
        }

        public static ParityBigInt Add(ParityBigInt a, ParityBigInt b)
        {
            if (a.Sign == 0) return b;
            if (b.Sign == 0) return a;
            if (a.Sign == b.Sign) return AddMag(a, b, a.Sign);
            var cmp = CmpMag(a, b);
            if (cmp == 0) return new ParityBigInt([], 0, 0);
            return cmp > 0 ? SubMag(a, b, a.Sign) : SubMag(b, a, b.Sign);
        }

        public static ParityBigInt Sub(ParityBigInt a, ParityBigInt b) => Add(a, b.Neg());

        public static ParityBigInt Mul(ParityBigInt a, ParityBigInt b)
        {
            if (a.Sign == 0 || b.Sign == 0) return new ParityBigInt([], 0, 0);
            var n = a.Length + b.Length;
            var outArr = new uint[n];
            for (var i = 0; i < a.Length; i++)
            {
                ulong carry = 0;
                for (var j = 0; j < b.Length; j++)
                {
                    var cur = outArr[i + j] + ((ulong)a.limbs[i] * b.limbs[j]) + carry;
                    outArr[i + j] = (uint)cur;
                    carry = cur >> 32;
                }
                var k = i + b.Length;
                while (carry != 0UL && k < n)
                {
                    var cur = outArr[k] + carry;
                    outArr[k] = (uint)cur;
                    carry = cur >> 32;
                    k++;
                }
            }
            return Normalize(outArr, n, a.Sign * b.Sign);
        }

        public static void DivRem(ParityBigInt a, ParityBigInt b, out ParityBigInt q, out ParityBigInt r, ref int err, int div0Code)
        {
            if (b.Sign == 0)
            {
                if (err == 0) err = div0Code;
                q = new([], 0, 0);
                r = new([], 0, 0);
                return;
            }
            if (a.Sign == 0 || CmpMag(a, b) < 0)
            {
                q = new([], 0, 0);
                r = a;
                return;
            }
            DivRemCore(a, b, out q, out r);
        }

        public ParityBigInt ShiftLeft(int shift)
        {
            if (Sign == 0 || shift == 0) return this;
            if (shift < 0) return ShiftRightUnsigned(unchecked(0u - (uint)shift));
            return ShiftLeftUnsigned((uint)shift);
        }

        public ParityBigInt ShiftRight(int shift)
        {
            if (Sign == 0 || shift == 0) return this;
            if (shift < 0) return ShiftLeftUnsigned(unchecked(0u - (uint)shift));
            return ShiftRightUnsigned((uint)shift);
        }

        private ParityBigInt ShiftLeftUnsigned(uint shift)
        {
            var wordShift = (int)(shift >> 5);
            var bitShift = (int)(shift & 31u);
            var outLen = Length + wordShift + (bitShift != 0 ? 1 : 0);
            var outArr = new uint[outLen];
            if (bitShift == 0)
            {
                for (var i = 0; i < Length; i++) outArr[i + wordShift] = limbs[i];
            }
            else
            {
                var carry = 0u;
                for (var i = 0; i < Length; i++)
                {
                    outArr[i + wordShift] = (limbs[i] << bitShift) | carry;
                    carry = limbs[i] >> (32 - bitShift);
                }
                outArr[Length + wordShift] = carry;
            }
            return Normalize(outArr, outLen, Sign);
        }

        private ParityBigInt ShiftRightUnsigned(uint shift)
        {
            var wordShift = shift >> 5;
            var bitShift = (int)(shift & 31u);
            if (wordShift >= (uint)Length) return Sign < 0 ? new ParityBigInt(OneLimb, 1, -1) : new ParityBigInt([], 0, 0);
            var ws = (int)wordShift;
            var nonzero = HasShiftedOutBits(ws, bitShift);
            var mainLen = Length - ws;
            var outArr = new uint[mainLen + 1];
            CopyShiftedRight(outArr, mainLen, ws, bitShift);
            if (Sign < 0 && nonzero) IncrementLimbs(outArr);
            return Normalize(outArr, outArr.Length, Sign);
        }

        public ParityBigInt BitNot() => Add(this, new ParityBigInt(OneLimb, 1, 1)).Neg();

        public static ParityBigInt Bitwise(ParityBigInt a, ParityBigInt b, int opKind)
        {
            var n = Math.Max(a.Length, b.Length);
            var extA = a.Sign < 0 ? 0xffffffffu : 0u;
            var extB = b.Sign < 0 ? 0xffffffffu : 0u;
            var resNeg = ApplyBitOp(extA, extB, opKind) != 0u;
            var outLen = n + (resNeg ? 1 : 0);
            if (outLen == 0) return new ParityBigInt([], 0, 0);
            var outArr = new uint[outLen];
            var ca = a.Sign < 0 ? 1UL : 0UL;
            var cb = b.Sign < 0 ? 1UL : 0UL;
            var cr = resNeg ? 1UL : 0UL;
            for (var i = 0; i < n; i++)
            {
                var la = TwosCompLimb(i < a.Length ? a.limbs[i] : 0u, a.Sign < 0, ref ca);
                var lb = TwosCompLimb(i < b.Length ? b.limbs[i] : 0u, b.Sign < 0, ref cb);
                outArr[i] = TwosCompLimb(ApplyBitOp(la, lb, opKind), resNeg, ref cr);
            }
            if (resNeg) outArr[n] = (uint)cr;
            return Normalize(outArr, outLen, resNeg ? -1 : 1);
        }

        public static ParityBigInt Gcd(ParityBigInt a, ParityBigInt b)
        {
            var x = a.Abs();
            var y = b.Abs();
            var err = 0;
            while (y.Sign != 0)
            {
                DivRem(x, y, out _, out var r, ref err, 1);
                x = y;
                y = r;
            }
            return x;
        }

        private static uint ApplyBitOp(uint a, uint b, int opKind) => opKind switch
        {
            0 => a & b,
            1 => a | b,
            _ => a ^ b
        };

        private static uint TwosCompLimb(uint limb, bool neg, ref ulong carry)
        {
            if (!neg) return limb;
            var t = (~limb) + carry;
            carry = t >> 32;
            return (uint)t;
        }

        private static void DivRemCore(ParityBigInt a, ParityBigInt b, out ParityBigInt q, out ParityBigInt r)
        {
            var qLimbs = new uint[a.Length];
            var rLimbs = new uint[b.Length + 1];
            var rLen = 0;
            for (var bit = (a.Length * 32) - 1; bit >= 0; bit--)
            {
                var carry = (a.limbs[bit >> 5] >> (bit & 31)) & 1u;
                foreach (ref var limb in rLimbs.AsSpan(0, rLen))
                {
                    var nextCarry = limb >> 31;
                    limb = (limb << 1) | carry;
                    carry = nextCarry;
                }
                if (carry != 0u) rLimbs[rLen++] = carry;
                if (CmpMag(new ParityBigInt(rLimbs, rLen, rLen > 0 ? 1 : 0), b) >= 0)
                {
                    SubLimbsInPlace(rLimbs, ref rLen, b);
                    qLimbs[bit >> 5] |= 1u << (bit & 31);
                }
            }
            q = Normalize(qLimbs, a.Length, a.Sign * b.Sign);
            r = Normalize(rLimbs, rLen, a.Sign);
        }

        private bool HasShiftedOutBits(int wordShift, int bitShift)
        {
            var limit = Math.Min(wordShift, Length);
            foreach (ref readonly var limb in limbs.AsSpan(0, limit))
            {
                if (limb != 0u) return true;
            }
            return bitShift != 0 && wordShift < Length && (limbs[wordShift] & ((1u << bitShift) - 1u)) != 0u;
        }

        private void CopyShiftedRight(uint[] outArr, int mainLen, int wordShift, int bitShift)
        {
            for (var i = 0; i < mainLen; i++)
            {
                if (bitShift == 0)
                {
                    outArr[i] = limbs[i + wordShift];
                }
                else
                {
                    var lo = limbs[i + wordShift] >> bitShift;
                    var hi = i + wordShift + 1 < Length ? (limbs[i + wordShift + 1] << (32 - bitShift)) : 0u;
                    outArr[i] = lo | hi;
                }
            }
        }

        private static void IncrementLimbs(uint[] arr)
        {
            ulong carry = 1;
            foreach (ref var limb in arr.AsSpan())
            {
                if (carry == 0UL) break;
                var cur = limb + carry;
                limb = (uint)cur;
                carry = cur >> 32;
            }
        }

        private static void SubLimbsInPlace(uint[] rLimbs, ref int rLen, ParityBigInt b)
        {
            ulong borrow = 0;
            for (var i = 0; i < rLen; i++)
            {
                ulong rv = rLimbs[i];
                var bv = (i < b.Length ? b.limbs[i] : 0UL) + borrow;
                if (rv >= bv)
                {
                    rLimbs[i] = (uint)(rv - bv);
                    borrow = 0;
                }
                else
                {
                    rLimbs[i] = (uint)((1UL << 32) + rv - bv);
                    borrow = 1;
                }
            }
            while (rLen > 0 && rLimbs[rLen - 1] == 0u) rLen--;
        }

        private static int CmpMag(ParityBigInt a, ParityBigInt b)
        {
            if (a.Length != b.Length) return a.Length < b.Length ? -1 : 1;
            for (var i = a.Length - 1; i >= 0; i--)
            {
                if (a.limbs[i] != b.limbs[i]) return a.limbs[i] < b.limbs[i] ? -1 : 1;
            }
            return 0;
        }

        private static ParityBigInt AddMag(ParityBigInt a, ParityBigInt b, int sign)
        {
            var n = Math.Max(a.Length, b.Length) + 1;
            var outArr = new uint[n];
            ulong carry = 0;
            for (var i = 0; i < n; i++)
            {
                var cur = (i < a.Length ? a.limbs[i] : 0UL) + (i < b.Length ? b.limbs[i] : 0UL) + carry;
                outArr[i] = (uint)cur;
                carry = cur >> 32;
            }
            return Normalize(outArr, n, sign);
        }

        private static ParityBigInt SubMag(ParityBigInt big, ParityBigInt smallV, int sign)
        {
            var outArr = new uint[big.Length];
            ulong borrow = 0;
            for (var i = 0; i < big.Length; i++)
            {
                ulong av = big.limbs[i];
                var bv = (i < smallV.Length ? smallV.limbs[i] : 0UL) + borrow;
                if (av >= bv)
                {
                    outArr[i] = (uint)(av - bv);
                    borrow = 0;
                }
                else
                {
                    outArr[i] = (uint)((1UL << 32) + av - bv);
                    borrow = 1;
                }
            }
            return Normalize(outArr, big.Length, sign);
        }

        private static ParityBigInt Normalize(uint[] arr, int len, int sign)
        {
            while (len > 0 && arr[len - 1] == 0u) len--;
            return len == 0 ? new ParityBigInt([], 0, 0) : new ParityBigInt(arr, len, sign < 0 ? -1 : 1);
        }
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct ParityVec256Double(double e0, double e1, double e2, double e3)
    {
        private readonly double v0 = e0;
        private readonly double v1 = e1;
        private readonly double v2 = e2;
        private readonly double v3 = e3;

        public static ParityVec256Double Create(double s) => new(s, s, s, s);
        public static ParityVec256Double Add(ParityVec256Double a, ParityVec256Double b) => new(a.v0 + b.v0, a.v1 + b.v1, a.v2 + b.v2, a.v3 + b.v3);
        public static ParityVec256Double Sub(ParityVec256Double a, ParityVec256Double b) => new(a.v0 - b.v0, a.v1 - b.v1, a.v2 - b.v2, a.v3 - b.v3);
        public static ParityVec256Double Mul(ParityVec256Double a, ParityVec256Double b) => new(a.v0 * b.v0, a.v1 * b.v1, a.v2 * b.v2, a.v3 * b.v3);
        public static ParityVec256Double Div(ParityVec256Double a, ParityVec256Double b) => new(a.v0 / b.v0, a.v1 / b.v1, a.v2 / b.v2, a.v3 / b.v3);
        public static ParityVec256Double Min(ParityVec256Double a, ParityVec256Double b) => new(Math.Min(a.v0, b.v0), Math.Min(a.v1, b.v1), Math.Min(a.v2, b.v2), Math.Min(a.v3, b.v3));
        public static ParityVec256Double Max(ParityVec256Double a, ParityVec256Double b) => new(Math.Max(a.v0, b.v0), Math.Max(a.v1, b.v1), Math.Max(a.v2, b.v2), Math.Max(a.v3, b.v3));
        public static ParityVec256Double Abs(ParityVec256Double a) => new(Math.Abs(a.v0), Math.Abs(a.v1), Math.Abs(a.v2), Math.Abs(a.v3));
        public static ParityVec256Double Sqrt(ParityVec256Double a) => new(Math.Sqrt(a.v0), Math.Sqrt(a.v1), Math.Sqrt(a.v2), Math.Sqrt(a.v3));
        public static double Sum(ParityVec256Double a) => (((0.0 + a.v0) + a.v1) + a.v2) + a.v3;
        public static double Dot(ParityVec256Double a, ParityVec256Double b) => Sum(Mul(a, b));

        public double GetElement(int index, out int error)
        {
            error = 0;
            return index switch
            {
                0 => v0,
                1 => v1,
                2 => v2,
                3 => v3,
                _ => SetErr(out error)
            };
        }

        public ParityVec256Double WithElement(int index, double value, out int error)
        {
            error = 0;
            return index switch
            {
                0 => new ParityVec256Double(value, v1, v2, v3),
                1 => new ParityVec256Double(v0, value, v2, v3),
                2 => new ParityVec256Double(v0, v1, value, v3),
                3 => new ParityVec256Double(v0, v1, v2, value),
                _ => SetErrVec(this, out error)
            };
        }

        private static double SetErr(out int error)
        {
            error = 1;
            return 0.0;
        }

        private static ParityVec256Double SetErrVec(ParityVec256Double v, out int error)
        {
            error = 1;
            return v;
        }
    }
}
