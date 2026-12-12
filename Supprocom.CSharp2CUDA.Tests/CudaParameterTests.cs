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
    [InlineData("public static int[] Rows = [1];", "static")]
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
}
