using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.FastPath;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFastPathDiagnosticParityTests
{
    private const string TopLevelPrivateStructSource = """
        using Supprocom.CSharp2CUDA;

        private struct P { public int X; }

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) => a;
        }
        """;

    private const string NonUnsafeStructPointerFieldSource = """
        using Supprocom.CSharp2CUDA;

        internal struct PtrBox { public int* P; }

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) => a;
        }
        """;

    private const string InconsistentFieldAccessibilitySource = """
        using Supprocom.CSharp2CUDA;

        internal struct A { public int X; }
        public struct B { public A F; }

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) => a;
        }
        """;

    private const string CudaDeviceWithoutUsingNamespaceSource = """
        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) { return a; }
        }
        """;

    private const string ThreadIdxWithoutStaticUsingSource = """
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        internal static unsafe class T
        {
            [CudaDevice]
            static uint F() { return threadIdx.x; }
        }
        """;

    private const string UInt3WithStaticUsingOnlySource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        internal static unsafe class T
        {
            [CudaDevice]
            static uint F(uint3 v) { return v.x; }
        }
        """;

    private const string UnqualifiedOtherClassMethodSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class OtherClass
        {
            [CudaDevice]
            public static int Helper(int a) => a + 1;
        }

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) { return Helper(a); }
        }
        """;

    private const string DuplicateUsingSystemSource = """
        using System;
        using System;
        using Supprocom.CSharp2CUDA;

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) { return a; }
        }
        """;

    private const string MalformedPragmaWarningKeywordSource = """
        #pragma warning foo
        using Supprocom.CSharp2CUDA;

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) { return a; }
        }
        """;

    private const string MalformedPragmaWarningSignSource = """
        #pragma warning disable +1
        using Supprocom.CSharp2CUDA;

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) { return a; }
        }
        """;

    private const string MalformedPragmaWarningOverflowSource = """
        #pragma warning disable 999999999999
        using Supprocom.CSharp2CUDA;

        internal static unsafe class T
        {
            [CudaDevice]
            static int F(int a) { return a; }
        }
        """;

    public static TheoryData<string, string, string> Item1FailingCases() => new()
    {
        { "item1-block-shadow", WrapDeviceMethod("static int F(int a){ { int x = 2; a += x; } int x = a; return x; }"), "CS0136" },
        { "item1-for-shadow", WrapDeviceMethod("static int F(int a){ for (int i = 0; i < a; i++) a--; int i = 3; return i; }"), "CS0136" },
        { "item1-while-shadow", WrapDeviceMethod("static int F(int a){ while (a > 3) { int t = a; a -= t; } int t = 1; return a + t; }"), "CS0136" },
        { "item1-if-shadow", WrapDeviceMethod("static int F(int a){ if (a > 3) { int t = a; a -= t; } else { a++; } int t = 1; return a + t; }"), "CS0136" },
        { "item1-byte-plus-assign-int", WrapDeviceMethod("static int F(byte a, int b){ a += b; return a; }"), "CS0266" },
        { "item1-if-embedded-decl", WrapDeviceMethod("static int F(int a){ if (a > 0) int x = 1; return a; }"), "CS1023" },
        { "item1-inconsistent-param-accessibility", WrapClassMembers("struct P { public int X; } [CudaDevice] public static int F(P a){ return a.X; }"), "CS0051" },
        { "item1-const-cast-byte-overflow", WrapDeviceMethod("static int F(int a){ return (byte)300 + a; }"), "CS0221" },
        { "item1-const-cast-uint-negative", WrapDeviceMethod("static uint F(int a){ return (uint)-1; }"), "CS0221" }
    };

    public static TheoryData<string, string, string> LexerAndLiteralErrorCases() => new()
    {
        { "double-literal-overflow", WrapDeviceMethod("static double F() { return 1e400; }"), "CS0594" },
        { "float-literal-overflow", WrapDeviceMethod("static float F() { return 1e40f; }"), "CS0594" },
        { "int-literal-overflow", WrapDeviceMethod("static ulong F() { return 99999999999999999999999; }"), "CS1021" },
        { "empty-char-literal", WrapDeviceMethod("static char F() { return ''; }"), "CS1011" },
        { "multi-char-literal", WrapDeviceMethod("static char F() { return 'ab'; }"), "CS1012" },
        { "malformed-pragma-warning-overflow", MalformedPragmaWarningOverflowSource, "CS1021" }
    };

    public static TheoryData<string, string, string> DeclarationAndAccessibilityErrorCases() => new()
    {
        { "duplicate-modifier", WrapDeviceMethod("public public static int F() => 0;"), "CS1004" },
        { "conflicting-access-modifiers", WrapDeviceMethod("public internal static int F() => 0;"), "CS0107" },
        { "top-level-private-struct", TopLevelPrivateStructSource, "CS1527" },
        { "readonly-struct-mutable-field", WrapClassMembers("public readonly struct S { public int X; } [CudaDevice] static int F(int a) => a;"), "CS8340" },
        { "non-unsafe-struct-pointer-field", NonUnsafeStructPointerFieldSource, "CS0214" },
        { "struct-member-same-name", WrapClassMembers("public struct S { public int S; } [CudaDevice] static int F(int a) => a;"), "CS0542" },
        { "method-same-name-as-class", WrapDeviceMethod("static int T(int a) => a;"), "CS0542" },
        { "inconsistent-return-accessibility", WrapClassMembers("struct P { public int X; } [CudaDevice] public static P F() { return default(P); }"), "CS0050" },
        { "inconsistent-field-accessibility", InconsistentFieldAccessibilitySource, "CS0052" },
        { "inaccessible-private-struct-field", WrapClassMembers("public struct P { int X; } [CudaDevice] static int F(P a) { return a.X; }"), "CS0122" },
        { "struct-layout-cycle", WrapClassMembers("public struct A { public B X; } public struct B { public A Y; } [CudaDevice] static int F(int a) => a;"), "CS0523" },
        { "duplicate-parameter-name", WrapDeviceMethod("static int F(int a, int a) { return a; }"), "CS0100" },
        { "duplicate-method-signature", WrapClassMembers("[CudaDevice] static int F(int a) => a; [CudaDevice] static int F(int b) => b;"), "CS0111" }
    };

    public static TheoryData<string, string, string> UsingAndResolutionErrorCases() => new()
    {
        { "math-without-using-system", WrapDeviceMethod("static double F(double x) { return Math.Sqrt(x); }"), "CS0103" },
        { "int32-without-using-system", WrapDeviceMethod("static int F() { Int32 x = 1; return x; }"), "CS0246" },
        { "cudadevice-without-using-namespace", CudaDeviceWithoutUsingNamespaceSource, "CS0246" },
        { "threadidx-without-static-using", ThreadIdxWithoutStaticUsingSource, "CS0103" },
        { "uint3-with-static-using-only", UInt3WithStaticUsingOnlySource, "CS0246" },
        { "unqualified-other-class-method", UnqualifiedOtherClassMethodSource, "CS0103" }
    };

    public static TheoryData<string, string, string> StatementAndFlowErrorCases() => new()
    {
        { "else-embedded-decl", WrapDeviceMethod("static int F(int a) { if (a > 0) a++; else int x = 1; return a; }"), "CS1023" },
        { "while-embedded-decl", WrapDeviceMethod("static int F(int a) { while (a > 0) int x = 1; return a; }"), "CS1023" },
        { "for-embedded-decl", WrapDeviceMethod("static int F(int a) { for (int i = 0; i < a; i++) int x = 1; return a; }"), "CS1023" },
        { "do-embedded-decl", WrapDeviceMethod("static int F(int a) { do int x = 1; while (a > 0); return a; }"), "CS1023" },
        { "for-const-initializer", WrapDeviceMethod("static int F(int a) { for (const int i = 0; i < a; i++) a--; return a; }"), "CS1525" },
        { "break-outside-loop", WrapDeviceMethod("static int F(int a) { break; return a; }"), "CS0139" },
        { "continue-outside-loop", WrapDeviceMethod("static int F(int a) { continue; return a; }"), "CS0139" },
        { "switch-fall-through", WrapDeviceMethod("static int F(int a) { switch (a) { case 0: a++; case 1: return a; default: return 0; } }"), "CS0163" },
        { "switch-duplicate-case", WrapDeviceMethod("static int F(int a) { switch (a) { case 1: return 1; case 1: return 2; default: return 0; } }"), "CS0152" },
        { "switch-non-constant-case", WrapDeviceMethod("static int F(int a, int b) { switch (a) { case b: return 1; default: return 0; } }"), "CS9135" },
        { "missing-return-path", WrapDeviceMethod("static int F(int a) { if (a > 0) return a; }"), "CS0161" },
        { "unassigned-local-read", WrapDeviceMethod("static int F() { int x; return x; }"), "CS0165" },
        { "unassigned-struct-field-read", WrapClassMembers("public struct P { public int X; public int Y; } [CudaDevice] static int F() { P p; p.X = 1; return p.Y; }"), "CS0170" },
        { "duplicate-local-same-scope", WrapDeviceMethod("static int F(int a) { int x = 1; int x = 2; return a + x; }"), "CS0128" },
        { "local-shadows-parameter", WrapDeviceMethod("static int F(int a) { int a = 1; return a; }"), "CS0136" },
        { "local-conflicts-with-simple-name", WrapClassMembers("private const int X = 1; [CudaDevice] static int F(int a) { if (a > 0) { int y = X; a += y; } int X = a; return X; }"), "CS0844" },
        { "expression-not-valid-statement", WrapDeviceMethod("static int F(int a) { a + 1; return a; }"), "CS0201" }
    };

    public static TheoryData<string, string, string> ExpressionAndConversionErrorCases() => new()
    {
        { "byte-plus-assign-300", WrapDeviceMethod("static int F(byte a) { a += 300; return a; }"), "CS0031" },
        { "int-plus-assign-long", WrapDeviceMethod("static int F(int a) { a += 1L; return a; }"), "CS0266" },
        { "double-to-int-implicit", WrapDeviceMethod("static int F() { int a = 1.5; return a; }"), "CS0266" },
        { "int-to-bool-implicit", WrapDeviceMethod("static bool F() { bool b = 1; return b; }"), "CS0029" },
        { "if-int-condition", WrapDeviceMethod("static int F(int a) { if (a) return 1; return 0; }"), "CS0029" },
        { "explicit-cast-int-to-bool", WrapDeviceMethod("static bool F() { return (bool)1; }"), "CS0030" },
        { "explicit-cast-bool-to-int", WrapDeviceMethod("static int F() { return (int)true; }"), "CS0030" },
        { "const-cast-ulong-negative", WrapDeviceMethod("static ulong F() { ulong u = (ulong)-1; return u; }"), "CS0221" },
        { "const-cast-shift-long-to-int", WrapDeviceMethod("static int F() { int x = (int)(1L << 40); return x; }"), "CS0221" },
        { "const-cast-ulong-max-to-long", WrapDeviceMethod("static long F() { long x = (long)ulong.MaxValue; return x; }"), "CS0221" },
        { "const-cast-double-to-int-overflow", WrapDeviceMethod("static int F() { int x = (int)1e20; return x; }"), "CS0221" },
        { "const-negate-int-min-overflow", WrapDeviceMethod("static int F() { int x = -int.MinValue; return x; }"), "CS0220" },
        { "const-int-max-plus-one-overflow", WrapDeviceMethod("static int F() { int x = int.MaxValue + 1; return x; }"), "CS0220" },
        { "const-ulong-max-plus-one-overflow", WrapDeviceMethod("static ulong F() { ulong x = ulong.MaxValue + 1UL; return x; }"), "CS0220" }
    };

    public static TheoryData<string, string, string> ConstantMutabilityAndCallErrorCases() => new()
    {
        { "const-div-by-zero", WrapDeviceMethod("static int F() { int x = 1 / 0; return x; }"), "CS0020" },
        { "const-non-constant-initializer", WrapDeviceMethod("static int F(int a) { const int c = a; return c; }"), "CS0133" },
        { "assign-to-const-local", WrapDeviceMethod("static int F() { const int c = 1; c = 2; return c; }"), "CS0131" },
        { "assign-to-readonly-struct-field", WrapClassMembers("public readonly struct S { public readonly int X; } [CudaDevice] static int F(S s) { s.X = 1; return s.X; }"), "CS0191" },
        { "assign-to-in-parameter", WrapDeviceMethod("static int F(in int a) { a = 1; return a; }"), "CS8331" },
        { "assign-to-rvalue-expression", WrapDeviceMethod("static int F(int a) { (a + 1) = 2; return a; }"), "CS0131" },
        { "address-of-const", WrapDeviceMethod("static int F() { const int c = 1; int* p = &c; return *p; }"), "CS0211" },
        { "var-null-initializer", WrapDeviceMethod("static int F() { var x = null; return 0; }"), "CS0815" },
        { "stackalloc-initializer-length-mismatch", WrapDeviceMethod("static int F() { int* p = stackalloc int[2] { 1 }; return p[0]; }"), "CS0847" },
        { "dereference-void-pointer", WrapDeviceMethod("static int F(void* p) { return *p; }"), "CS0242" },
        { "call-wrong-argument-count", WrapClassMembers("static int Helper(int a) => a + 1; [CudaDevice] static int F(int a) { return Helper(a, 1); }"), "CS1501" },
        { "call-missing-ref-modifier", WrapClassMembers("static int Helper(ref int a) => a; [CudaDevice] static int F(int a) { return Helper(a); }"), "CS1620" }
    };

    public static TheoryData<string, string, string> WarningParityCases() => new()
    {
        { "self-compare-not-equal-int", WrapDeviceMethod("static bool F(int a) { return a != a; }"), "CS1718" },
        { "self-compare-equal-int", WrapDeviceMethod("static bool F(int a) { return a == a; }"), "CS1718" },
        { "self-compare-less-int", WrapDeviceMethod("static bool F(int a) { return a < a; }"), "CS1718" },
        { "self-compare-not-equal-double", WrapDeviceMethod("static bool F(double d) { return d != d; }"), "CS1718" },
        { "self-assign", WrapDeviceMethod("static int F(int a) { a = a; return a; }"), "CS1717" },
        { "chained-assign-unused-local", WrapDeviceMethod("static int F() { byte d; int e = d = 200; return e; }"), "CS0219" },
        { "unused-assigned-local", WrapDeviceMethod("static int F(int a) { int unused = 42; return a; }"), "CS0219" },
        { "unused-unassigned-local", WrapDeviceMethod("static int F(int a) { int unused; return a; }"), "CS0168" },
        { "unreachable-after-return", WrapDeviceMethod("static int F(int a) { return a; int dead = 1; }"), "CS0162" },
        { "unreachable-if-false", WrapDeviceMethod("static int F(int a) { if (false) a++; return a; }"), "CS0162" },
        { "unreachable-for-increment", WrapDeviceMethod("static int F(int a) { for (int i = 0; i < a; i++) { return i; } return 0; }"), "CS0162" },
        { "empty-if-statement", WrapDeviceMethod("static int F(int a) { if (a > 0); return a; }"), "CS0642" },
        { "empty-else-statement", WrapDeviceMethod("static int F(int a) { if (a > 0) a++; else; return a; }"), "CS0642" },
        { "const-compare-byte-out-of-range", WrapDeviceMethod("static int F(byte a) { if (a == 300) return 1; return 0; }"), "CS0652" },
        { "const-compare-uint-negative", WrapDeviceMethod("static int F(uint a) { if (a < -1) return 1; return 0; }"), "CS0652" },
        { "bitwise-or-sign-extended-int", WrapDeviceMethod("static int F(sbyte a) { int r = 0x100 | a; return r; }"), "CS0675" }
    };

    public static TheoryData<string, string, string> DirectiveAndUsingWarningParityCases() => new()
    {
        { "duplicate-using-system", DuplicateUsingSystemSource, "CS0105" },
        { "malformed-pragma-warning-keyword", MalformedPragmaWarningKeywordSource, "CS1634" },
        { "malformed-pragma-warning-sign", MalformedPragmaWarningSignSource, "CS1692" }
    };

    public static TheoryData<string, string> ValidFastPathAcceptedCases() => new()
    {
        { "sibling-for-loops", WrapDeviceMethod("static int F(int a) { for (int i = 0; i < a; i++) a--; for (int i = 0; i < 3; i++) a++; return a; }") },
        { "byte-compound-add-in-range", WrapDeviceMethod("static int F(byte a) { a += 5; return a; }") },
        { "const-cast-byte-in-range", WrapDeviceMethod("static int F(int a) { return (byte)200 + a; }") },
        { "short-compound-add-cast-short", WrapDeviceMethod("static short F(int a) { short s = 1; s += (short)a; return s; }") }
    };

    [Theory]
    [MemberData(nameof(Item1FailingCases))]
    public void Item1InvalidCSharpCasesNeverPassFastPathAndMatchRoslynErrors(
        string caseName,
        string source,
        string expectedDiagnosticId)
    {
        AssertInvalidCSharpMatchesRoslyn(caseName, source, expectedDiagnosticId);
    }

    [Theory]
    [MemberData(nameof(LexerAndLiteralErrorCases))]
    [MemberData(nameof(DeclarationAndAccessibilityErrorCases))]
    [MemberData(nameof(UsingAndResolutionErrorCases))]
    [MemberData(nameof(StatementAndFlowErrorCases))]
    [MemberData(nameof(ExpressionAndConversionErrorCases))]
    [MemberData(nameof(ConstantMutabilityAndCallErrorCases))]
    public void SystematicInvalidCSharpMatrixNeverPassesFastPathAndMatchesRoslynErrors(
        string caseName,
        string source,
        string expectedDiagnosticId)
    {
        AssertInvalidCSharpMatchesRoslyn(caseName, source, expectedDiagnosticId);
    }

    [Fact]
    public void UsingFunctionsNamespaceWithoutFunctionsReferenceNeverPassesFastPathAndReportsCs0234()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            internal static unsafe class T
            {
                [CudaDevice]
                static int F(int a) { return a; }
            }
            """;

        var compilation = CudaTestCompiler.CreateCompilation(source)
            .RemoveReferences(CudaTestCompiler.FunctionsStubReference);

        Assert.Null(FastPathTranspiler.TryTranspileCompilation(compilation, CreateColdOptions()));

        var fastResult = CudaTranspiler.Transpile(compilation, CreateColdOptions());
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, CreateColdOptions());

        Assert.False(fastResult.Succeeded);
        Assert.False(roslynResult.Succeeded);
        Assert.Empty(fastResult.Source);
        Assert.Contains(
            fastResult.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                string.Equals(diagnostic.Id, "CS0234", StringComparison.Ordinal));
        AssertDiagnosticsMatch(roslynResult.Diagnostics, fastResult.Diagnostics);
    }

    [Theory]
    [MemberData(nameof(WarningParityCases))]
    [MemberData(nameof(DirectiveAndUsingWarningParityCases))]
    public void CompilerWarningCasesBailOutOfFastPathAndMatchRoslynWarningsAndOutput(
        string caseName,
        string source,
        string expectedDiagnosticId)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);

        Assert.Null(FastPathTranspiler.TryTranspileCompilation(compilation, CreateColdOptions()));
        Assert.Null(FastPathTranspiler.TryTranspileSources(
            [new CudaTranspilationCacheKey.SourceInput("input.cs", SourceText.From(source, Encoding.UTF8))],
            CreateColdOptions()));

        var fastResult = CudaTranspiler.Transpile(compilation, CreateColdOptions());
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, CreateColdOptions());

        Assert.Equal(roslynResult.Succeeded, fastResult.Succeeded);
        Assert.True(
            fastResult.Succeeded,
            string.Concat("[", caseName, "] ", FormatDiagnostics(fastResult.Diagnostics)));
        Assert.Contains(
            fastResult.Diagnostics,
            diagnostic => diagnostic.Severity == DiagnosticSeverity.Warning &&
                string.Equals(diagnostic.Id, expectedDiagnosticId, StringComparison.Ordinal));
        AssertDiagnosticsMatch(roslynResult.Diagnostics, fastResult.Diagnostics);
        Assert.Equal(roslynResult.Source, fastResult.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastResult.EntryPoints);
    }

    [Theory]
    [MemberData(nameof(ValidFastPathAcceptedCases))]
    public void ValidEdgeCasesStayAcceptedByFastPathAndMatchRoslynByteForByte(
        string caseName,
        string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        var fastOnly = FastPathTranspiler.TryTranspileCompilation(compilation, CreateColdOptions());

        Assert.NotNull(fastOnly);
        Assert.True(
            fastOnly.Succeeded,
            string.Concat("[", caseName, "] ", FormatDiagnostics(fastOnly.Diagnostics)));
        Assert.Empty(fastOnly.Diagnostics);

        var fastResult = CudaTranspiler.Transpile(compilation, CreateColdOptions());
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, CreateColdOptions());

        Assert.True(
            roslynResult.Succeeded,
            string.Concat("[", caseName, "] ", FormatDiagnostics(roslynResult.Diagnostics)));
        Assert.True(
            fastResult.Succeeded,
            string.Concat("[", caseName, "] ", FormatDiagnostics(fastResult.Diagnostics)));
        Assert.Empty(roslynResult.Diagnostics);
        Assert.Empty(fastResult.Diagnostics);
        Assert.Equal(roslynResult.Source, fastOnly.Source);
        Assert.Equal(roslynResult.Source, fastResult.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastOnly.EntryPoints);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastResult.EntryPoints);
    }

    [Fact]
    public void UncheckedConstantCastSucceedsViaRoslynFallbackAndMatchesRoslynByteForByte()
    {
        var source = WrapDeviceMethod("static uint F() { return unchecked((uint)-1); }");
        var compilation = CudaTestCompiler.CreateCompilation(source);

        Assert.Null(FastPathTranspiler.TryTranspileCompilation(compilation, CreateColdOptions()));

        var fastResult = CudaTranspiler.Transpile(compilation, CreateColdOptions());
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, CreateColdOptions());

        Assert.True(roslynResult.Succeeded, FormatDiagnostics(roslynResult.Diagnostics));
        Assert.True(fastResult.Succeeded, FormatDiagnostics(fastResult.Diagnostics));
        Assert.Empty(roslynResult.Diagnostics);
        Assert.Empty(fastResult.Diagnostics);
        Assert.Equal(roslynResult.Source, fastResult.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastResult.EntryPoints);
    }

    [Fact]
    public void ByteCompoundLeftShiftMatchesRoslynByteForByte()
    {
        var source = WrapDeviceMethod("static byte F() { byte a = 1; int b = 2; a <<= b; return a; }");
        var compilation = CudaTestCompiler.CreateCompilation(source);

        var fastOnly = FastPathTranspiler.TryTranspileCompilation(compilation, CreateColdOptions());
        var fastResult = CudaTranspiler.Transpile(compilation, CreateColdOptions());
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, CreateColdOptions());

        Assert.True(roslynResult.Succeeded, FormatDiagnostics(roslynResult.Diagnostics));
        Assert.True(fastResult.Succeeded, FormatDiagnostics(fastResult.Diagnostics));
        Assert.Empty(roslynResult.Diagnostics);
        Assert.Empty(fastResult.Diagnostics);
        Assert.Equal(roslynResult.Source, fastResult.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastResult.EntryPoints);

        if (fastOnly is not null)
        {
            Assert.True(fastOnly.Succeeded, FormatDiagnostics(fastOnly.Diagnostics));
            Assert.Empty(fastOnly.Diagnostics);
            Assert.Equal(roslynResult.Source, fastOnly.Source);
            AssertEntryPointsEqual(roslynResult.EntryPoints, fastOnly.EntryPoints);
        }
    }

    private static void AssertInvalidCSharpMatchesRoslyn(
        string caseName,
        string source,
        string expectedDiagnosticId)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);

        Assert.Null(FastPathTranspiler.TryTranspileCompilation(compilation, CreateColdOptions()));
        Assert.Null(FastPathTranspiler.TryTranspileSources(
            [new CudaTranspilationCacheKey.SourceInput("input.cs", SourceText.From(source, Encoding.UTF8))],
            CreateColdOptions()));

        var fastResult = CudaTranspiler.Transpile(compilation, CreateColdOptions());
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, CreateColdOptions());

        Assert.False(fastResult.Succeeded, string.Concat("[", caseName, "] Expected transpilation failure."));
        Assert.False(roslynResult.Succeeded, string.Concat("[", caseName, "] Expected Roslyn transpilation failure."));
        Assert.Empty(fastResult.Source);
        Assert.Contains(
            fastResult.Diagnostics,
            diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                string.Equals(diagnostic.Id, expectedDiagnosticId, StringComparison.Ordinal));
        AssertDiagnosticsMatch(roslynResult.Diagnostics, fastResult.Diagnostics);
    }

    private static string WrapDeviceMethod(string methodDeclaration) => $$"""
        using Supprocom.CSharp2CUDA;

        internal static unsafe class T
        {
            [CudaDevice]
            {{methodDeclaration}}
        }
        """;

    private static string WrapClassMembers(string members) => $$"""
        using Supprocom.CSharp2CUDA;

        internal static unsafe class T
        {
            {{members}}
        }
        """;

    private static CudaTranspilationOptions CreateColdOptions() => new()
    {
        Cache = new CudaTranspilationCache(maxMemoryEntries: 0)
    };

    private static void AssertDiagnosticsMatch(
        ImmutableArray<Diagnostic> expected,
        ImmutableArray<Diagnostic> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Id, actual[i].Id);
            Assert.Equal(expected[i].Severity, actual[i].Severity);
        }
    }

    private static void AssertEntryPointsEqual(
        ImmutableArray<CudaEntryPoint> expected,
        ImmutableArray<CudaEntryPoint> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedEntry in expected)
        {
            Assert.Equal(expectedEntry, actual[index]);
            index++;
        }
    }

    private static string FormatDiagnostics(ImmutableArray<Diagnostic> diagnostics)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in diagnostics)
        {
            if (!first)
                builder.AppendLine();
            builder.Append(diagnostic.ToString());
            first = false;
        }
        return builder.ToString();
    }
}
