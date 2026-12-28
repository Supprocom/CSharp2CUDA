using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaParameterTests
{
    private const string Rows = "Demo.Layout.Rows";

    private static string Module(string members, string typeModifiers = "static", string attribute = "[CudaParameter]") =>
        $$"""
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        namespace Demo;

        [TranspileToCUDA]
        internal {{typeModifiers}} unsafe class Layout
        {
            {{attribute}} public static int Rows = 128;

            {{members}}
        }
        """;

    private static string Typed(string type, string initializer) =>
        $$"""
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Layout
        {
            [CudaParameter] public static {{type}} P{{initializer}};

            [CudaDevice]
            private static {{type}} Get() => P;

            [CudaGlobal]
            private static void Run(int* output) { _ = Get(); output[0] = 1; }
        }
        """;

    private const string ReadKernel =
        "[CudaGlobal] private static void Run(int* output) { output[0] = Rows; }";

    private static CudaTranspilationOptions Options(Dictionary<string, object>? specializations = null) =>
        new()
        {
            Specializations = specializations ?? [],
        };

    private static Dictionary<string, object> Spec(string key, object value) =>
        new(StringComparer.Ordinal) { [key] = value };

    private static T One<T>(IEnumerable<T> items)
    {
        var list = items.ToList();
        Assert.True(list.Count is 1, $"Expected exactly one element but found {list.Count}.");
        return list[0];
    }

    private static string Describe(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private static void AssertFailsWith(CudaTranspilationResult result, string id)
    {
        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic =>
            string.Equals(diagnostic.Id, id, StringComparison.Ordinal));
    }

    private static void AssertInvalidSpecialization(CudaTranspilationResult result, string name)
    {
        AssertFailsWith(result, "CS2CUDA049");
        var diagnostic = result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA049", StringComparison.Ordinal));
        Assert.StartsWith(
            $"Specialization '{name}' does not match a [CudaParameter] field: ",
            diagnostic.GetMessage(CultureInfo.InvariantCulture),
            StringComparison.Ordinal);
    }

    [Fact]
    public void BakedByInitializerEmitsTheLiteralAndNoSymbol()
    {
        var result = CudaTestCompiler.Transpile(Module(ReadKernel));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("= 128);", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Rows", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void BakedBySpecializationOverridesTheInitializer()
    {
        var result = CudaTestCompiler.Transpile(
            Module(ReadKernel),
            Options(Spec(Rows, 64)));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("= 64);", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("= 128);", result.Source, StringComparison.Ordinal);
    }

    public static TheoryData<string, string, string> PrimitiveLiterals => new()
    {
        { "bool", " = true", "return true;" },
        { "byte", " = 200", "return 200;" },
        { "sbyte", " = -5", "return -5;" },
        { "short", " = -300", "return -300;" },
        { "ushort", " = 60000", "return 60000;" },
        { "int", " = 123456", "return 123456;" },
        { "int", " = int.MinValue", "return (-2147483647 - 1);" },
        { "uint", " = 4000000000u", "return 4000000000u;" },
        { "long", " = 5L", "return 5LL;" },
        { "ulong", " = 7UL", "return 7ull;" },
        { "float", " = 1.5f", "return 1.5f;" },
        { "double", " = 2.25", "return 2.25;" },
        { "char", " = 'A'", "return 65;" },
    };

    [Theory]
    [MemberData(nameof(PrimitiveLiterals))]
    public void BakedParametersFormatEveryPrimitiveType(string type, string initializer, string expected)
    {
        var result = CudaTestCompiler.Transpile(Typed(type, initializer));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains(expected, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void BakedParametersTakeTheirTypeFromTheSpecializationValue()
    {
        var result = CudaTestCompiler.Transpile(
            Typed("double", string.Empty),
            Options(Spec("Demo.Layout.P", 0.1)));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("return 0.1;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void BakedParameterIsAcceptedInEveryShapePosition()
    {
        var members = """
            [CudaGlobal]
            private static void Run(int* output)
            {
                System.Span<int> shared = sharedArray<int>("shared_buf", Rows);
                int* stack = stackalloc int[Rows];
                int[] fixedArray = new int[Rows];
                shared[0] = stack[0] + fixedArray[0];
                output[0] = shared[0];
            }
            """;

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("[128]", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void OtherNonConstantShapesKeepTheirDiagnostics()
    {
        var members = "[CudaGlobal] private static void Run(int* output, int n) { System.Span<int> shared = sharedArray<int>(\"shared_buf\", n); output[0] = 1; }";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA005");
    }

    [Theory]
    [InlineData("Rows = 1;")]
    [InlineData("Rows += 1;")]
    [InlineData("Rows++;")]
    [InlineData("Layout.Rows--;")]
    public void WritingAParameterIsAnError(string statement)
    {
        var members = $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Fact]
    public void ReadingAParameterInAnIndexIsNotAWrite()
    {
        var members = "[CudaGlobal] private static void Run(int* output) { output[Rows - 127] = 1; }";

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
    }

    [Fact]
    public void BakedParameterWithoutAValueIsAnError()
    {
        var source = Module(ReadKernel).Replace("Rows = 128", "Rows", StringComparison.Ordinal);

        var result = CudaTestCompiler.Transpile(source);

        AssertFailsWith(result, "CS2CUDA048");
        Assert.Contains(Rows, result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA048", StringComparison.Ordinal)).GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void ANonConstantInitializerNeedsASpecialization()
    {
        var source = Module(ReadKernel).Replace("Rows = 128", "Rows = System.Environment.ProcessorCount", StringComparison.Ordinal);

        AssertFailsWith(CudaTestCompiler.Transpile(source), "CS2CUDA048");
        var result = CudaTestCompiler.Transpile(source, Options(Spec(Rows, 8)));
        Assert.True(result.Succeeded, Describe(result));
    }

    [Fact]
    public void ASpecializationNamingNoParameterIsAnError() =>
        AssertInvalidSpecialization(
            CudaTestCompiler.Transpile(Module(ReadKernel), Options(Spec("Demo.Layout.Nope", 1))),
            "Demo.Layout.Nope");

    [Theory]
    [InlineData(1L)]
    [InlineData(1u)]
    [InlineData(1.0)]
    [InlineData("1")]
    public void ASpecializationOfTheWrongTypeIsAnError(object value) =>
        AssertInvalidSpecialization(
            CudaTestCompiler.Transpile(Module(ReadKernel), Options(Spec(Rows, value))),
            Rows);

    [Fact]
    public void ASpecializationNamingAnInvalidParameterReportsTheDeclaration()
    {
        var result = CudaTestCompiler.Transpile(
            Module(ReadKernel, attribute: "[CudaParameter]").Replace("public static int Rows", "public static readonly int Rows", StringComparison.Ordinal),
            Options(Spec(Rows, 1)));

        AssertFailsWith(result, "CS2CUDA013");
        Assert.DoesNotContain(result.Diagnostics, static diagnostic =>
            string.Equals(diagnostic.Id, "CS2CUDA049", StringComparison.Ordinal));
    }

    [Fact]
    public void KernelNamesUseAttributeOrMethodName()
    {
        var plain = CudaTestCompiler.Transpile(Module(ReadKernel));
        Assert.Equal("Run", One(plain.EntryPoints).CudaName);

        var source = Module(ReadKernel).Replace("[CudaGlobal]", "[CudaGlobal(Name = \"from_attribute\")]", StringComparison.Ordinal);
        var named = CudaTestCompiler.Transpile(source);
        Assert.Equal("from_attribute", One(named.EntryPoints).CudaName);
    }

    [Theory]
    [InlineData("public static readonly int Rows = 1;", "static")]
    [InlineData("public const int Rows = 1;", "static")]
    [InlineData("public int Rows = 1;", "")]
    [InlineData("public static string Rows = \"x\";", "static")]
    [InlineData("public static System.IntPtr Rows;", "static")]
    [InlineData("public static decimal Rows;", "static")]
    [InlineData("public static string[] Rows = [\"x\"];", "static")]
    [InlineData("public static int[,] Rows = new int[,] { { 1 } };", "static")]
    [InlineData("public static readonly int[] Rows = [1];", "static")]
    public void InvalidParameterDeclarationsAreRejected(string field, string modifiers)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            [TranspileToCUDA]
            internal {{modifiers}} unsafe class Layout
            {
                [CudaParameter] {{field}}

                [CudaGlobal] public static void Run(int* output) { output[0] = 1; }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static diagnostic =>
            string.Equals(diagnostic.Id, "CS2CUDA013", StringComparison.Ordinal));
    }

    [Fact]
    public void OptionsRejectNullSpecializations()
    {
        var compilation = CudaTestCompiler.CreateCompilation(Module(ReadKernel));

        Assert.Throws<ArgumentException>(() => CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { Specializations = null! }));
    }

    [Fact]
    public void ParameterDeclaredAfterTheKernelStillWorksInShapes()
    {
        var source = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            namespace Demo;

            [TranspileToCUDA]
            internal static unsafe class Layout
            {
                [CudaGlobal]
                private static void Run(int* output) { System.Span<int> s = sharedArray<int>("s_buf", Rows); s[0] = 1; output[0] = s[0]; }

                [CudaParameter] public static int Rows = 32;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, Describe(result));
    }

    private const string TwiceDevice =
        "[CudaDevice] private static int Twice(in int value) => value * 2; ";

    [Fact]
    public void ABakedParameterPassedToAnInParameterCompiles()
    {
        var members = TwiceDevice +
            "[CudaGlobal] private static void Run(int* output) { output[0] = Twice(in Rows); }";

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
        Assert.DoesNotContain("&(Rows)", result.Source, StringComparison.Ordinal);
        Assert.Contains("= 128;", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("Bump(ref Rows);")]
    [InlineData("Make(out Rows);")]
    public void ARefOrOutParameterIsAWrite(string statement)
    {
        var members = "[CudaDevice] private static void Bump(ref int value) { value = 1; } " +
            "[CudaDevice] private static void Make(out int value) { value = 1; } " +
            $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Fact]
    public void FoldedExpressionsOfBakedParametersAreShapes()
    {
        var members = """
            [CudaParameter] public static int Pad = 10;
            private const int Base = 4;

            [CudaGlobal]
            private static void Run(int* output)
            {
                System.Span<int> shared = sharedArray<int>("shared_buf", Rows * 2);
                int* stack = stackalloc int[Rows + Pad];
                int[] fixedArray = new int[(Rows << 1) / 3];
                int* negated = stackalloc int[-(-Base) + (int)Pad % 7 - (Pad ^ 8) * 0 + 1];
                shared[0] = stack[0] + fixedArray[0] + negated[0];
                output[0] = shared[0];
            }
            """;

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("[256]", result.Source, StringComparison.Ordinal);
        Assert.Contains("[138]", result.Source, StringComparison.Ordinal);
        Assert.Contains("[85]", result.Source, StringComparison.Ordinal);
        Assert.Contains("[8]", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FoldingHonorsSpecializationValues()
    {
        var members = "[CudaGlobal] private static void Run(int* output) { System.Span<int> shared = sharedArray<int>(\"shared_buf\", Rows * 3); shared[0] = 1; output[0] = shared[0]; }";

        var result = CudaTestCompiler.Transpile(Module(members), Options(Spec(Rows, 5)));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("[15]", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("int.MaxValue + Rows")]
    [InlineData("Rows / (Rows - 128)")]
    [InlineData("Rows % (128 - Rows)")]
    [InlineData("-(int.MinValue + Rows - 128)")]
    [InlineData("Rows * 100000000")]
    public void OverflowAndDivisionByZeroAreNotConstants(string expression)
    {
        var members = $"[CudaGlobal] private static void Run(int* output) {{ System.Span<int> s = sharedArray<int>(\"s_buf\", {expression}); output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA005");
    }

    [Theory]
    [InlineData("output[P[0]] = 1;")]
    [InlineData("Bump(ref output[P[0]]);")]
    [InlineData("System.Span<int> s = new System.Span<int>(output, 4); s[P[0]] = 1;")]
    public void IndexingAWritableTargetByAnArrayParameterIsAllowed(string body)
    {
        var members = "[CudaParameter] public static int[] P = [0, 1]; " +
            "[CudaDevice] private static void Bump(ref int value) { value++; } " +
            $"[CudaGlobal] private static void Run(int* output) {{ {body} }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
    }

    [Theory]
    [InlineData("P[T[0]] = 1;")]
    [InlineData("Bump(ref P[T[0]]);")]
    [InlineData("P[T[0]] += 1;")]
    [InlineData("(output[0] == T[0] ? ref P[0] : ref output[0]) = 1;")]
    public void WritingAnArrayParameterIndexedByAConstantArrayIsRefused(string body)
    {
        var members =
            "[CudaConstant] private static readonly int[] T = [0, 1]; " +
            "[CudaParameter] public static int[] P = [0, 1]; " +
            "[CudaDevice] private static void Bump(ref int value) { value++; } " +
            $"[CudaGlobal] private static void Run(int* output) {{ {body} output[0] = 0; }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA020");
    }
}
