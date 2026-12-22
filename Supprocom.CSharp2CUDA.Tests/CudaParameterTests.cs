using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaParameterTests
{
    private const string Rows = "Demo.Layout.Rows";

    private static string Module(string members, string typeModifiers = "static", string attribute = "[CudaParameter]") =>
        $$"""
        using Supprocom.CSharp2CUDA;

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

    private static CudaTranspilationOptions Options(
        Dictionary<string, object>? specializations = null,
        string[]? runtime = null,
        Dictionary<string, string>? entryPoints = null) =>
        new()
        {
            Specializations = specializations ?? [],
            RuntimeParameters = runtime ?? [],
            EntryPointNames = entryPoints ?? [],
        };

    private static Dictionary<string, object> Spec(string key, object value) =>
        new(StringComparer.Ordinal) { [key] = value };

    private static Dictionary<string, string> Entry(string key, string value) =>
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

    [Fact]
    public void BakedByInitializerEmitsTheLiteralAndNoSymbol()
    {
        var result = CudaTestCompiler.Transpile(Module(ReadKernel));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("= 128);", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Rows", result.Source, StringComparison.Ordinal);
        var parameter = One(result.Manifest.Parameters);
        Assert.Equal(Rows, parameter.ManagedName);
        Assert.Equal("Rows", parameter.CudaName);
        Assert.Equal("int", parameter.CudaType);
        Assert.Equal(CudaParameterMode.Baked, parameter.Mode);
        Assert.Equal("128", parameter.BakedValue);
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
        Assert.Equal("64", One(result.Manifest.Parameters).BakedValue);
    }

    [Fact]
    public void CodeWithoutParametersHasNoParameterManifest()
    {
        var result = CudaTestCompiler.Transpile(
            "using Supprocom.CSharp2CUDA;\n[TranspileToCUDA] internal static unsafe class M { [CudaGlobal] private static void Run(int* o) { o[0] = 1; } }");

        Assert.True(result.Succeeded, Describe(result));
        Assert.Empty(result.Manifest.Parameters);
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
        { "float", " = 'a'", "return 97.0f;" },
        { "double", " = 'a'", "return 97.0;" },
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
    public void RuntimeParameterEmitsAConstantSymbolAndReadsItByName()
    {
        var result = CudaTestCompiler.Transpile(
            Module(ReadKernel),
            Options(runtime: [Rows]));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int Rows;", result.Source, StringComparison.Ordinal);
        Assert.Contains("= Rows);", result.Source, StringComparison.Ordinal);
        var parameter = One(result.Manifest.Parameters);
        Assert.Equal(Rows, parameter.ManagedName);
        Assert.Equal("Rows", parameter.CudaName);
        Assert.Equal("int", parameter.CudaType);
        Assert.Equal(CudaParameterMode.Runtime, parameter.Mode);
        Assert.Null(parameter.BakedValue);
    }

    [Fact]
    public void RuntimeParameterNeedsNoInitializerAndHonorsTheAttributeName()
    {
        var source = """
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            [TranspileToCUDA]
            internal static unsafe class Layout
            {
                [CudaParameter(Name = "row_count")] public static int Rows;

                [CudaGlobal] private static void Run(int* output) { output[0] = Rows; }
            }
            """;

        var result = CudaTestCompiler.Transpile(source, Options(runtime: [Rows]));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int row_count;", result.Source, StringComparison.Ordinal);
        Assert.Equal("row_count", One(result.Manifest.Parameters).CudaName);
    }

    [Fact]
    public void RuntimeParameterNamesJoinTheCollisionCheck()
    {
        var source = Module("[CudaDevice] private static int Rows2() => 1;")
            .Replace("Rows = 128", "Rows = 128; [CudaParameter(Name = \"same\")] public static int A = 1; [CudaParameter(Name = \"same\")] public static int B", StringComparison.Ordinal);

        var result = CudaTestCompiler.Transpile(source, Options(runtime: [Rows, "Demo.Layout.A", "Demo.Layout.B"]));

        AssertFailsWith(result, "CS2CUDA011");
    }

    [Fact]
    public void BakedParameterIsAcceptedInEveryShapePosition()
    {
        var members = """
            [CudaGlobal]
            private static void Run(int* output)
            {
                int* shared = Cuda.SharedArray<int>(Rows);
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

    [Theory]
    [InlineData("int* shared = Cuda.SharedArray<int>(Rows); shared[0] = 1;")]
    [InlineData("int* stack = stackalloc int[Rows]; stack[0] = 1;")]
    [InlineData("int[] fixedArray = new int[Rows]; fixedArray[0] = 1;")]
    public void RuntimeParameterInAShapePositionNamesTheParameter(string statement)
    {
        var members = $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members), Options(runtime: [Rows]));

        AssertFailsWith(result, "CS2CUDA050");
        var diagnostic = result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA050", StringComparison.Ordinal));
        Assert.Contains(Rows, diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void OtherNonConstantShapesKeepTheirDiagnostics()
    {
        var members = "[CudaGlobal] private static void Run(int* output, int n) { int* shared = Cuda.SharedArray<int>(n); output[0] = 1; }";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA013");
        Assert.DoesNotContain(result.Diagnostics, static diagnostic =>
            string.Equals(diagnostic.Id, "CS2CUDA050", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("Rows = 1;", false)]
    [InlineData("Rows += 1;", false)]
    [InlineData("Rows++;", false)]
    [InlineData("Rows = 1;", true)]
    [InlineData("Layout.Rows--;", true)]
    public void WritingAParameterIsAnError(string statement, bool runtime)
    {
        var members = $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members), runtime ? Options(runtime: [Rows]) : null);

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
        Assert.Contains(Rows, result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA048", StringComparison.Ordinal)).GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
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
        AssertFailsWith(
            CudaTestCompiler.Transpile(Module(ReadKernel), Options(Spec("Demo.Layout.Nope", 1))),
            "CS2CUDA049");

    [Fact]
    public void ARuntimeParameterNamingNoParameterIsAnError() =>
        AssertFailsWith(
            CudaTestCompiler.Transpile(Module(ReadKernel), Options(runtime: ["Demo.Layout.Nope"])),
            "CS2CUDA049");

    [Fact]
    public void AnEntryPointNameNamingNoKernelIsAnError() =>
        AssertFailsWith(
            CudaTestCompiler.Transpile(Module(ReadKernel), Options(entryPoints: Entry("Demo.Layout.Nope()", "k"))),
            "CS2CUDA049");

    [Fact]
    public void AParameterInSpecializationsAndRuntimeParametersIsAnError() =>
        AssertFailsWith(
            CudaTestCompiler.Transpile(
                Module(ReadKernel),
                Options(Spec(Rows, 1), [Rows])),
            "CS2CUDA049");

    [Theory]
    [InlineData(1L)]
    [InlineData(1u)]
    [InlineData(1.0)]
    [InlineData("1")]
    public void ASpecializationOfTheWrongTypeIsAnError(object value) =>
        AssertFailsWith(
            CudaTestCompiler.Transpile(Module(ReadKernel), Options(Spec(Rows, value))),
            "CS2CUDA049");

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
    public void EntryPointNamesRenameTheKernelEverywhere()
    {
        var result = CudaTestCompiler.Transpile(
            Module(ReadKernel),
            Options(entryPoints: Entry("Demo.Layout.Run(int*)", "renamed_kernel")));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("renamed_kernel(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Run(", result.Source, StringComparison.Ordinal);
        var entry = One(result.EntryPoints);
        Assert.Equal("renamed_kernel", entry.CudaName);
        Assert.Equal("renamed_kernel", One(result.Manifest.Kernels).CudaName);
        Assert.Equal(entry.ManagedName, One(result.Manifest.Kernels).ManagedName);
    }

    [Fact]
    public void EntryPointNamesOverrideTheAttributeName()
    {
        var source = Module(ReadKernel).Replace("[CudaGlobal]", "[CudaGlobal(Name = \"from_attribute\")]", StringComparison.Ordinal);

        var plain = CudaTestCompiler.Transpile(source);
        Assert.Equal("from_attribute", One(plain.EntryPoints).CudaName);

        var renamed = CudaTestCompiler.Transpile(
            source,
            Options(entryPoints: Entry(plain.EntryPoints[0].ManagedName, "from_options")));
        Assert.True(renamed.Succeeded, Describe(renamed));
        Assert.Equal("from_options", One(renamed.EntryPoints).CudaName);
    }

    [Fact]
    public void KernelNamesAreUnchangedWithoutEntryPointNames()
    {
        var result = CudaTestCompiler.Transpile(Module(ReadKernel));

        Assert.Equal("Run", One(result.EntryPoints).CudaName);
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
    public void OptionsRejectNullCollections()
    {
        var compilation = CudaTestCompiler.CreateCompilation(Module(ReadKernel));

        // null! on purpose: the argument checks are under test.
        Assert.Throws<ArgumentException>(() => CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { Specializations = null! }));
        Assert.Throws<ArgumentException>(() => CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { RuntimeParameters = null! }));
        Assert.Throws<ArgumentException>(() => CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { EntryPointNames = null! }));
    }

    [Fact]
    public void ParameterDeclaredAfterTheKernelStillWorksInShapes()
    {
        var source = """
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            [TranspileToCUDA]
            internal static unsafe class Layout
            {
                [CudaGlobal]
                private static void Run(int* output) { int* s = Cuda.SharedArray<int>(Rows); s[0] = 1; output[0] = s[0]; }

                [CudaParameter] public static int Rows = 32;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, Describe(result));
    }

    private const string TwiceDevice =
        "[CudaDevice] private static int Twice(in int value) => value * 2; ";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AParameterPassedToAnInParameterCompiles(bool runtime)
    {
        var members = TwiceDevice +
            "[CudaGlobal] private static void Run(int* output) { output[0] = Twice(in Rows); }";

        var result = CudaTestCompiler.Transpile(Module(members), runtime ? Options(runtime: [Rows]) : null);

        Assert.True(result.Succeeded, Describe(result));
        if (runtime)
        {
            Assert.Contains("&(Rows)", result.Source, StringComparison.Ordinal);
        }
        else
        {
            Assert.DoesNotContain("&(Rows)", result.Source, StringComparison.Ordinal);
            Assert.Contains("= 128;", result.Source, StringComparison.Ordinal);
        }
    }

    [Theory]
    [InlineData("Bump(ref Rows);", false)]
    [InlineData("Bump(ref Rows);", true)]
    [InlineData("Make(out Rows);", false)]
    [InlineData("Make(out Rows);", true)]
    public void ARefOutOrAddressOfParameterIsAWrite(string statement, bool runtime)
    {
        var members = "[CudaDevice] private static void Bump(ref int value) { value = 1; } " +
            "[CudaDevice] private static void Make(out int value) { value = 1; } " +
            $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members), runtime ? Options(runtime: [Rows]) : null);

        AssertFailsWith(result, "CS2CUDA020");
    }

    private const string Tables =
        "[CudaParameter] public static int[] Table = [1, 2]; " +
        "[CudaConstant] private static readonly int[] Fixed = [3, 4]; " +
        "[CudaDevice] private static void Bump(ref int value) { value = 1; } ";

    [Theory]
    [InlineData("ref int r = ref Table[0]; r = 5;", false)]
    [InlineData("ref int r = ref Table[1]; r++;", false)]
    [InlineData("ref int r = ref Table[1]; r += 2;", false)]
    [InlineData("ref int r = ref Table[1]; Bump(ref r);", false)]
    [InlineData("ref int r = ref Table[0]; ref int q = ref r; q = 5;", false)]
    [InlineData("int x = 0; ref int r = ref x; r = ref Table[0]; r = 5;", false)]
    [InlineData("ref int r = ref Fixed[0]; r = 5;", false)]
    [InlineData("ref int r = ref Rows; r = 5;", true)]
    public void AWriteThroughARefToATableOrParameterIsAnError(string statement, bool runtime)
    {
        var members = Tables + $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members), runtime ? Options(runtime: [Rows]) : null);

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Theory]
    [InlineData("First() = 5;")]
    [InlineData("Bump(ref First());")]
    [InlineData("ref int r = ref First(); r++;")]
    public void AWriteThroughAReturnedRefToAParameterTableIsAnError(string statement)
    {
        var members = Tables + "[CudaDevice] private static ref int First() => ref Table[0]; " +
            $"[CudaGlobal] private static void Run(int* output) {{ {statement} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Theory]
    [InlineData("output[Table[0]] = 1;", false)]
    [InlineData("*(output + Rows) = 1;", false)]
    [InlineData("*(output + Rows) = 1;", true)]
    [InlineData("*(Rows + output) += 1;", false)]
    [InlineData("Bump(ref output[Rows]);", true)]
    public void AParameterReadOnTheWayToAWriteIsNotAWrite(string statement, bool runtime)
    {
        var members = Tables + $"[CudaGlobal] private static void Run(int* output) {{ {statement} }}";

        var result = CudaTestCompiler.Transpile(Module(members), runtime ? Options(runtime: [Rows]) : null);

        Assert.True(result.Succeeded, Describe(result));
    }

    [Theory]
    [InlineData("Rows = 7;")]
    [InlineData("Layout.Rows++;")]
    [InlineData("ref int r = ref Rows; r = 7;")]
    [InlineData("Table[0] = 7;")]
    [InlineData("Table = [7];")]
    [InlineData("Init();")]
    public void AStaticConstructorThatAssignsABakedParameterIsAnError(string statement)
    {
        var members = Tables + $"static Layout() {{ {statement} }} " +
            "private static void Init() { Rows = 7; } " +
            "[CudaGlobal] private static void Run(int* output) { output[0] = Rows + Table[0]; }";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA020");
    }

    [Fact]
    public void HostCodeAssigningAParameterAndAStaticConstructorReadingItStayAllowed()
    {
        var members = "static Layout() { int x = Rows; x++; _ = x; } " +
            "public static void Specialize(int rows) { Rows = rows; } " +
            "[CudaGlobal] private static void Run(int* output) { output[0] = Rows; }";

        var baked = CudaTestCompiler.Transpile(Module(members));
        var runtime = CudaTestCompiler.Transpile(
            Module("static Layout() { Rows = 7; } " + ReadKernel),
            Options(runtime: [Rows]));
        var specialized = CudaTestCompiler.Transpile(
            Module("static Layout() { Rows = 7; } " + ReadKernel),
            Options(Spec(Rows, 7)));

        Assert.True(baked.Succeeded, Describe(baked));
        Assert.True(runtime.Succeeded, Describe(runtime));
        Assert.True(specialized.Succeeded, Describe(specialized));
    }

    [Fact]
    public void ReadingThroughARefToATableIsNotAWrite()
    {
        var members = Tables +
            "[CudaGlobal] private static void Run(int* output) { ref int r = ref Table[0]; ref int q = ref Fixed[1]; output[r] = q; }";

        var result = CudaTestCompiler.Transpile(Module(members));

        Assert.True(result.Succeeded, Describe(result));
    }

    private const string Overloads = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Layout
        {
            [CudaParameter] public static byte B = 200;
            [CudaParameter] public static short S = -3;
            [CudaParameter] public static char C = 'A';

            private static int Pick(int value) => 1;
            private static int Pick(byte value) => 2;
            private static int Pick(short value) => 3;
            private static int Pick(char value) => 4;

            [CudaGlobal(Name = "k")]
            private static void Run(int* output) { output[0] = Pick(B) * 100 + Pick(S) * 10 + Pick(C); }
        }
        """;

    [Fact]
    public void ASmallBakedParameterKeepsItsTypeAsAnArgument()
    {
        var result = CudaTestCompiler.Transpile(Overloads);

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("Pick(((unsigned char)(200)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("Pick(((short)(-3)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("Pick(((unsigned short)(65)))", result.Source, StringComparison.Ordinal);
    }

    [CudaFact]
    public void CudaPicksTheOverloadManagedCodePicksForASmallBakedParameter()
    {
        var result = CudaTestCompiler.Transpile(Overloads);
        Assert.True(result.Succeeded, Describe(result));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var output = runtime.Allocate<int>([0]);
        try
        {
            runtime.Launch("k", 1, 1, 0, output);

            Assert.Equal(234, runtime.Read<int>(output, 1)[0]);
        }
        finally
        {
            runtime.Free(output);
        }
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
                int* shared = Cuda.SharedArray<int>(Rows * 2);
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
        var members = "[CudaGlobal] private static void Run(int* output) { int* shared = Cuda.SharedArray<int>(Rows * 3); shared[0] = 1; output[0] = shared[0]; }";

        var result = CudaTestCompiler.Transpile(Module(members), Options(Spec(Rows, 5)));

        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("[15]", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("Cuda.SharedArray<int>(Rows * Width)", "int* s = {0}; s[0] = 1;")]
    [InlineData("Width + 1", "int* s = stackalloc int[{0}]; s[0] = 1;")]
    [InlineData("(Rows << 1) / Width", "int[] s = new int[{0}]; s[0] = 1;")]
    public void AMixWithARuntimeParameterIsRejected(string expression, string statement)
    {
        var members = "[CudaParameter] public static int Width; " +
            $"[CudaGlobal] private static void Run(int* output) {{ {string.Format(System.Globalization.CultureInfo.InvariantCulture, statement, expression)} output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members), Options(runtime: ["Demo.Layout.Width"]));

        AssertFailsWith(result, "CS2CUDA050");
        Assert.Contains("Demo.Layout.Width", result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA050", StringComparison.Ordinal)).GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("int.MaxValue + Rows")]
    [InlineData("Rows / (Rows - 128)")]
    [InlineData("Rows % (128 - Rows)")]
    [InlineData("-(int.MinValue + Rows - 128)")]
    [InlineData("Rows * 100000000")]
    public void OverflowAndDivisionByZeroAreNotConstants(string expression)
    {
        var members = $"[CudaGlobal] private static void Run(int* output) {{ int* s = Cuda.SharedArray<int>({expression}); output[0] = 1; }}";

        var result = CudaTestCompiler.Transpile(Module(members));

        AssertFailsWith(result, "CS2CUDA013");
        Assert.DoesNotContain(result.Diagnostics, static diagnostic =>
            string.Equals(diagnostic.Id, "CS2CUDA050", StringComparison.Ordinal));
    }

    [Fact]
    public void OverflowWithARuntimeParameterAlsoReportsTheParameter()
    {
        var members = "[CudaParameter] public static int Width; " +
            "[CudaGlobal] private static void Run(int* output) { int* s = Cuda.SharedArray<int>(int.MaxValue + Rows + Width); output[0] = 1; }";

        var result = CudaTestCompiler.Transpile(Module(members), Options(runtime: ["Demo.Layout.Width"]));

        AssertFailsWith(result, "CS2CUDA050");
        Assert.Contains(result.Diagnostics, static diagnostic =>
            string.Equals(diagnostic.Id, "CS2CUDA013", StringComparison.Ordinal));
    }
}
