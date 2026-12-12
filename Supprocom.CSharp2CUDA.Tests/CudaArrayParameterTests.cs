using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaArrayParameterTests
{
    private const string Weights = "Demo.Layout.Weights";

    private static string Module(string members, string field = "[CudaParameter] public static double[] Weights = [1.5, 2.5, 3.5];") =>
        $$"""
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Layout
        {
            {{field}}

            {{members}}
        }
        """;

    private const string SumKernel =
        "[CudaGlobal] private static void Run(double* output) { double sum = 0.0; for (var i = 0; i < Weights.Length; i++) sum += Weights[i]; output[0] = sum; }";

    private static CudaTranspilationOptions Options(
        Dictionary<string, object>? specializations = null,
        string[]? runtime = null) =>
        new()
        {
            Specializations = specializations ?? [],
            RuntimeParameters = runtime ?? [],
        };

    private static string Describe(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private static void AssertFailsWith(CudaTranspilationResult result, string id)
    {
        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic =>
            string.Equals(diagnostic.Id, id, StringComparison.Ordinal));
    }

    private static T One<T>(IEnumerable<T> items)
    {
        var list = items.ToList();
        Assert.True(list.Count is 1, $"Expected exactly one element but found {list.Count}.");
        return list[0];
    }

    public static TheoryData<string, string, string, string, int> ConstantElementTypes => new()
    {
        { "bool", "[true, false]", "bool", "{ true, false }", 2 },
        { "byte", "[0, 200]", "unsigned char", "{ 0, 200 }", 2 },
        { "sbyte", "[-5, 5]", "signed char", "{ -5, 5 }", 2 },
        { "short", "[-300, 300]", "short", "{ -300, 300 }", 2 },
        { "ushort", "[0, 60000]", "unsigned short", "{ 0, 60000 }", 2 },
        { "int", "[1, int.MinValue, int.MaxValue]", "int", "{ 1, (-2147483647 - 1), 2147483647 }", 3 },
        { "uint", "[0u, 4000000000u]", "unsigned int", "{ 0u, 4000000000u }", 2 },
        { "long", "[5L, long.MinValue]", "long long", "{ 5LL, (-9223372036854775807LL - 1LL) }", 2 },
        { "ulong", "[7UL, ulong.MaxValue]", "unsigned long long", "{ 7ull, 18446744073709551615ull }", 2 },
        { "float", "[1.5f, -0.25f, 3]", "float", "{ 1.5f, -0.25f, 3.0f }", 3 },
        { "double", "[0.1, 2.5, 1]", "double", "{ 0.1, 2.5, 1.0 }", 3 },
        { "char", "['A', 'z']", "unsigned short", "{ 65, 122 }", 2 },
    };

    [Theory]
    [MemberData(nameof(ConstantElementTypes))]
    public void ConstantArraysAcceptEveryPrimitiveElementType(string type, string initializer, string ctype, string list, int count)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Constants
            {
                [CudaConstant]
                private static readonly {{type}}[] Values = {{initializer}};

                [CudaGlobal]
                private static void Run({{type}}* output) { output[0] = Values[1]; }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains($"__device__ __constant__ {ctype} Values[{count}] = {list};", result.Source, StringComparison.Ordinal);
        var constant = One(result.Manifest.ConstantArrays);
        Assert.Equal(ctype, constant.ElementType);
    }

    [Fact]
    public void ConstantIntArraysKeepTheirExactText()
    {
        var source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Constants
            {
                [CudaConstant]
                private static readonly int[] Values = [1, -2, int.MinValue];

                [CudaGlobal]
                private static void Run(int* output) { output[0] = Values[0]; }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int Values[3] = { 1, -2, (-2147483647 - 1) };", result.Source, StringComparison.Ordinal);
        Assert.Equal("int", One(result.Manifest.ConstantArrays).ElementType);
    }

    [Fact]
    public void ConstantDoubleLiteralsRoundTrip()
    {
        var values = new[] { 0.1, 1.0 / 3.0, 1e-300, 123456789.123456789, double.Epsilon };
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Constants
            {
                [CudaConstant]
                private static readonly double[] Values = [{{string.Join(", ", values.Select(static value => value.ToString("R", CultureInfo.InvariantCulture)))}}];

                [CudaGlobal]
                private static void Run(double* output) { output[0] = Values[0]; }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, Describe(result));
        var line = result.Source.Split('\n').First(static text => text.Contains("Values[", StringComparison.Ordinal) && text.Contains("= {", StringComparison.Ordinal));
        var body = line[(line.IndexOf("{ ", StringComparison.Ordinal) + 2)..line.IndexOf(" }", StringComparison.Ordinal)];
        var parsed = body.Split(", ").Select(static text => double.Parse(text, CultureInfo.InvariantCulture)).ToArray();
        Assert.Equal(values, parsed);
    }

    [Fact]
    public void BakedArrayFromTheInitializerEmitsAnInitializedConstantArray()
    {
        var result = CudaTestCompiler.Transpile(Module(SumKernel));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ double Weights[3] = { 1.5, 2.5, 3.5 };", result.Source, StringComparison.Ordinal);
        Assert.Contains("(Weights)[", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Weights_length", result.Source, StringComparison.Ordinal);
        var parameter = One(result.Manifest.Parameters);
        Assert.Equal(Weights, parameter.ManagedName);
        Assert.Equal("Weights", parameter.CudaName);
        Assert.Equal("double[]", parameter.CudaType);
        Assert.Equal(CudaParameterMode.Baked, parameter.Mode);
        Assert.Equal("{ 1.5, 2.5, 3.5 }", parameter.BakedValue);
        Assert.Equal(3, parameter.Length);
        Assert.Empty(result.Manifest.ConstantArrays);
    }

    [Fact]
    public void BakedArrayFromASpecializationOverridesTheInitializer()
    {
        var result = CudaTestCompiler.Transpile(
            Module(SumKernel),
            Options(new Dictionary<string, object>(StringComparer.Ordinal) { [Weights] = Pair }));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("Weights[2] = { 0.5, 0.25 };", result.Source, StringComparison.Ordinal);
        var parameter = One(result.Manifest.Parameters);
        Assert.Equal("{ 0.5, 0.25 }", parameter.BakedValue);
        Assert.Equal(2, parameter.Length);
    }

    [Fact]
    public void BakedArrayNeedsNoInitializerWhenSpecialized()
    {
        var result = CudaTestCompiler.Transpile(
            Module(SumKernel, "[CudaParameter] public static double[] Weights;"),
            Options(new Dictionary<string, object>(StringComparer.Ordinal) { [Weights] = OneValue }));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("Weights[1] = { 4.0 };", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void BakedArrayLengthFoldsIntoShapes()
    {
        var members = """
            [CudaGlobal]
            private static void Run(double* output)
            {
                int* shared = Cuda.SharedArray<int>(Weights.Length);
                int* stack = stackalloc int[Weights.Length * 2 + 1];
                shared[0] = stack[0];
                output[0] = shared[0];
            }
            """;

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("[3]", result.Source, StringComparison.Ordinal);
        Assert.Contains("[7]", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ANonConstantBakedInitializerNeedsASpecialization()
    {
        var field = "[CudaParameter] public static double[] Weights = new double[] { System.Math.PI * System.Environment.ProcessorCount };";

        AssertFailsWith(CudaTestCompiler.Transpile(Module(SumKernel, field)), "CS2CUDA048");
        var result = CudaTestCompiler.Transpile(
            Module(SumKernel, field),
            Options(new Dictionary<string, object>(StringComparer.Ordinal) { [Weights] = OneValue }));
        Assert.True(result.Succeeded, Describe(result));
    }

    [Fact]
    public void BakedArrayWithoutAnInitializerOrSpecializationIsAnError() =>
        AssertFailsWith(
            CudaTestCompiler.Transpile(Module(SumKernel, "[CudaParameter] public static double[] Weights;")),
            "CS2CUDA048");

    [Theory]
    [MemberData(nameof(WrongSpecializations))]
    public void ASpecializationOfTheWrongArrayTypeIsAnError(object value) =>
        AssertFailsWith(
            CudaTestCompiler.Transpile(
                Module(SumKernel),
                Options(new Dictionary<string, object>(StringComparer.Ordinal) { [Weights] = value })),
            "CS2CUDA049");

    private static readonly double[] Pair = [0.5, 0.25];
    private static readonly double[] OneValue = [4.0];
    private static readonly int[] WrongInts = [1];
    private static readonly float[] WrongFloats = [1.0f];
    private static readonly double[][] Jagged = [[1.0]];

    public static TheoryData<object> WrongSpecializations => new()
    {
        WrongInts,
        WrongFloats,
        1.0,
        new List<double>(OneValue),
        Jagged,
    };

    [Fact]
    public void AnEmptyBakedArrayIsAnError()
    {
        AssertFailsWith(
            CudaTestCompiler.Transpile(Module(SumKernel, "[CudaParameter] public static double[] Weights = [];")),
            "CS2CUDA016");
        AssertFailsWith(
            CudaTestCompiler.Transpile(
                Module(SumKernel),
                Options(new Dictionary<string, object>(StringComparer.Ordinal) { [Weights] = Array.Empty<double>() })),
            "CS2CUDA016");
    }

    [Fact]
    public void RuntimeArrayEmitsBothSymbolsAndIndexesThePointer()
    {
        var result = CudaTestCompiler.Transpile(
            Module(SumKernel, "[CudaParameter] public static double[] Weights;"),
            Options(runtime: [Weights]));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ const double* Weights;", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ __constant__ int Weights_length;", result.Source, StringComparison.Ordinal);
        Assert.Contains("(Weights)[", result.Source, StringComparison.Ordinal);
        Assert.True(result.Source.Split("Weights_length").Length > 2, "Weights_length is declared and read.");
        var parameter = One(result.Manifest.Parameters);
        Assert.Equal("double[]", parameter.CudaType);
        Assert.Equal(CudaParameterMode.Runtime, parameter.Mode);
        Assert.Null(parameter.BakedValue);
        Assert.Null(parameter.Length);
    }

    [Fact]
    public void RuntimeArrayWithAnInitializerStillEmitsASymbol()
    {
        var result = CudaTestCompiler.Transpile(Module(SumKernel), Options(runtime: [Weights]));

        Assert.True(result.Succeeded, Describe(result));
        Assert.DoesNotContain("= {", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RuntimeArrayLengthInAShapePositionIsAnError()
    {
        var members = "[CudaGlobal] private static void Run(double* output) { int* shared = Cuda.SharedArray<int>(Weights.Length); shared[0] = 1; output[0] = 1; }";

        var result = CudaTestCompiler.Transpile(Module(members), Options(runtime: [Weights]));

        AssertFailsWith(result, "CS2CUDA050");
    }

    [Theory]
    [InlineData("Weights[0] = 1.0;", false)]
    [InlineData("Weights[0] += 1.0;", false)]
    [InlineData("Weights[0]++;", false)]
    [InlineData("Weights = null;", false)]
    [InlineData("Weights[0] = 1.0;", true)]
    [InlineData("Weights[1]--;", true)]
    [InlineData("Weights = null;", true)]
    [InlineData("Layout.Weights[0] = 2.0;", true)]
    public void WritingAnArrayParameterIsAnError(string statement, bool runtime)
    {
        var members = $"[CudaGlobal] private static void Run(double* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(
            Module(members),
            runtime ? Options(runtime: [Weights]) : null);

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Theory]
    [InlineData("Bump(ref Weights[0]);", false)]
    [InlineData("Bump(ref Weights[0]);", true)]
    public void ARefArrayElementOfAParameterIsAWrite(string statement, bool runtime)
    {
        var members = "[CudaDevice] private static void Bump(ref double value) { value = 1.0; } " +
            $"[CudaGlobal] private static void Run(double* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(
            Module(members),
            runtime ? Options(runtime: [Weights]) : null);

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Fact]
    public void ReadingAnArrayParameterIsNotAWrite()
    {
        var members = "[CudaGlobal] private static void Run(double* output) { output[0] = Weights[1]; }";

        Assert.True(CudaTestCompiler.Transpile(Module(members)).Succeeded);
        Assert.True(CudaTestCompiler.Transpile(Module(members), Options(runtime: [Weights])).Succeeded);
    }

    [Fact]
    public void RuntimeArrayNamesJoinTheCollisionCheck()
    {
        var field = "[CudaParameter] public static double[] Weights; [CudaParameter] public static int Weights_length;";

        var result = CudaTestCompiler.Transpile(
            Module(SumKernel, field),
            Options(runtime: [Weights, "Demo.Layout.Weights_length"]));

        AssertFailsWith(result, "CS2CUDA011");
    }

    [Fact]
    public void BakedArrayNameJoinsTheCollisionCheck()
    {
        var field = "[CudaParameter] public static double[] Weights = [1.0]; [CudaParameter(Name = \"Weights\")] public static int Other;";

        var result = CudaTestCompiler.Transpile(
            Module(SumKernel, field),
            Options(runtime: ["Demo.Layout.Other"]));

        AssertFailsWith(result, "CS2CUDA011");
    }

    [Fact]
    public void ArrayParametersOfEveryPrimitiveTypeEmitTheirElementType()
    {
        var source = """
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            [TranspileToCUDA]
            internal static unsafe class Layout
            {
                [CudaParameter] public static int[] Ints = [1, 2];
                [CudaParameter] public static ulong[] Longs;
                [CudaParameter] public static char[] Chars = ['a'];

                [CudaGlobal]
                private static void Run(int* output) { output[0] = Ints[0] + (int)Longs[0] + Chars[0] + Ints.Length + Longs.Length; }
            }
            """;

        var result = CudaTestCompiler.Transpile(source, Options(runtime: ["Demo.Layout.Longs"]));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int Ints[2] = { 1, 2 };", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ __constant__ const unsigned long long* Longs;", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ __constant__ unsigned short Chars[1] = { 97 };", result.Source, StringComparison.Ordinal);
        var types = result.Manifest.Parameters.Select(static item => item.CudaType).OrderBy(static type => type, StringComparer.Ordinal);
        Assert.True(types.SequenceEqual(["int[]", "unsigned long long[]", "unsigned short[]"], StringComparer.Ordinal), string.Join(";", types));
    }
}
