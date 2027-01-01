using Microsoft.CodeAnalysis;
using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// Pure text and diagnostic tests for Supprocom.CSharp2CUDA.Functions attributes, layout, and metadata.
// Zero reference to Supprocom.CSharp2CUDA.Functions; zero CUDA compilation or execution.
public sealed class CudaFunctionsLayoutTests
{
    private const string Stubs = """
        using System;
        using System.Runtime.CompilerServices;
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.Method | AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Struct | AttributeTargets.Class, Inherited = false)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [CudaName("__align__")]
            [AttributeUsage(AttributeTargets.Struct)]
            public sealed class CudaAlignAttribute(int bytes) : Attribute
            {
                public int Bytes { get; } = bytes;
            }

            [CudaName("no_unique_address")]
            [AttributeUsage(AttributeTargets.Field)]
            public sealed class CudaNoUniqueAddressAttribute : Attribute;

            [AttributeUsage(AttributeTargets.Parameter)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;

            [CudaName("wchar_t")]
            [StructLayout(LayoutKind.Sequential)]
            public readonly record struct CudaWChar
            {
                public CudaWChar(int value) => Value = value;
                public int Value { get; }
            }

            public static partial class CudaCalls
            {
                [CudaName("static_assert")]
                public static void static_assert(bool condition, string message) { }

                [CudaName("sizeof")]
                public static int @sizeof<T>() where T : unmanaged => 0;

                [CudaName("__func__")]
                public static ReadOnlySpan<byte> __func__([CallerMemberName] string member = "") => [];

                [CudaName("std::is_standard_layout_v")]
                public static bool is_standard_layout<T>() where T : unmanaged => false;

                [CudaName("std::is_layout_compatible_v")]
                public static bool is_layout_compatible<T, TOther>()
                    where T : unmanaged
                    where TOther : unmanaged => false;
            }
        }
        """;

    [Theory]
    // CudaAlignEmitsCudaAlignQualifierAndUpdatesLayout
    [InlineData(
        """
        [CudaAlign(16)]
        struct Aligned16
        {
            public int X;
        }

        [CudaAlign(16)]
        struct EmptyAligned16
        {
        }

        [CudaDevice]
        static int Run() => CudaCalls.@sizeof<Aligned16>() + CudaCalls.@sizeof<EmptyAligned16>();

        [CudaGlobal]
        static void Kernel(Aligned16* a, EmptyAligned16* b) { }
        """,
        "struct __align__(16) Aligned16",
        "struct __align__(16) EmptyAligned16",
        "((int)sizeof(Aligned16))",
        "((int)sizeof(EmptyAligned16))",
        "static_assert(sizeof(Aligned16) == 16,",
        "static_assert(alignof(Aligned16) == 16,",
        "static_assert(sizeof(EmptyAligned16) == 16,",
        "static_assert(alignof(EmptyAligned16) == 16,")]
    // CudaNoUniqueAddressEmitsAttributeAndZeroSizesEmptyMembers
    [InlineData(
        """
        struct Empty { }
        struct Holder { [CudaNoUniqueAddress] public Empty Tag; public int Value; }
        struct TwoTags { [CudaNoUniqueAddress] public Empty First; [CudaNoUniqueAddress] public Empty Second; }
        struct NonEmpty { public int A; }
        struct WithNonEmpty { [CudaNoUniqueAddress] public NonEmpty First; public int Second; }

        [CudaDevice]
        static int Run() =>
            CudaCalls.@sizeof<Holder>() +
            CudaCalls.@sizeof<TwoTags>() +
            CudaCalls.@sizeof<WithNonEmpty>();

        [CudaGlobal]
        static void Kernel(Holder* h, TwoTags* t, WithNonEmpty* w) { }
        """,
        "[[no_unique_address]] Empty Tag;",
        "[[no_unique_address]] Empty First;",
        "[[no_unique_address]] Empty Second;",
        "[[no_unique_address]] NonEmpty First;",
        "static_assert(sizeof(Holder) == 4,",
        "static_assert(alignof(Holder) == 4,",
        "static_assert(CSHARP2CUDA_OFFSETOF(Holder, Value) == 0,",
        "static_assert(sizeof(TwoTags) == 2,",
        "static_assert(alignof(TwoTags) == 1,",
        "static_assert(CSHARP2CUDA_OFFSETOF(TwoTags, First) == 0,",
        "static_assert(CSHARP2CUDA_OFFSETOF(TwoTags, Second) == 1,",
        "static_assert(sizeof(WithNonEmpty) == 8,",
        "static_assert(alignof(WithNonEmpty) == 4,")]
    // CudaNoUniqueAddressTracksRegularNestedAndTrailingEmptySubobjects
    [InlineData(
        """
        struct Empty { }
        struct RegularThenEmpty { public Empty First; [CudaNoUniqueAddress] public Empty Second; }
        struct Inner { [CudaNoUniqueAddress] public Empty A; public int X; }
        struct Outer { public Inner First; [CudaNoUniqueAddress] public Empty Second; }
        struct AfterInt { public int X; [CudaNoUniqueAddress] public Empty Tag; }

        [CudaDevice]
        static int Run() =>
            CudaCalls.@sizeof<RegularThenEmpty>() +
            CudaCalls.@sizeof<Outer>() +
            CudaCalls.@sizeof<AfterInt>();

        [CudaGlobal]
        static void Kernel(RegularThenEmpty* r, Outer* o, AfterInt* a) { }
        """,
        "static_assert(sizeof(RegularThenEmpty) == 2,",
        "static_assert(CSHARP2CUDA_OFFSETOF(RegularThenEmpty, First) == 0,",
        "static_assert(CSHARP2CUDA_OFFSETOF(RegularThenEmpty, Second) == 1,",
        "static_assert(CSHARP2CUDA_OFFSETOF(Outer, Second) == 4,",
        "static_assert(CSHARP2CUDA_OFFSETOF(AfterInt, Tag) == 4,")]
    // CudaNoUniqueAddressAvoidsConflictsForReverseOrderAndInlineArrays
    [InlineData(
        """
        struct Empty { }
        struct Inner { [CudaNoUniqueAddress] public Empty A; public int X; }
        struct Reverse { [CudaNoUniqueAddress] public Empty First; public Inner Second; }
        struct RevEmpty { [CudaNoUniqueAddress] public Empty First; public Empty Second; }
        [InlineArray(2)]
        struct Empty2 { private Empty _e0; }
        struct WithEmptyArray { public Empty2 Arr; [CudaNoUniqueAddress] public Empty Tag; }
        struct ReverseWithEmptyArray { [CudaNoUniqueAddress] public Empty First; public Empty2 Arr; }

        [CudaDevice]
        static int Run() =>
            CudaCalls.@sizeof<Reverse>() +
            CudaCalls.@sizeof<RevEmpty>() +
            CudaCalls.@sizeof<WithEmptyArray>() +
            CudaCalls.@sizeof<ReverseWithEmptyArray>();

        [CudaGlobal]
        static void Kernel(Reverse* r, RevEmpty* re, WithEmptyArray* w, ReverseWithEmptyArray* rw) { }
        """,
        "static_assert(CSHARP2CUDA_OFFSETOF(Reverse, First) == 0,",
        "static_assert(CSHARP2CUDA_OFFSETOF(Reverse, Second) == 4,",
        "static_assert(sizeof(Reverse) == 8,",
        "static_assert(CSHARP2CUDA_OFFSETOF(RevEmpty, First) == 0,",
        "static_assert(CSHARP2CUDA_OFFSETOF(RevEmpty, Second) == 1,",
        "static_assert(sizeof(RevEmpty) == 2,",
        "static_assert(CSHARP2CUDA_OFFSETOF(WithEmptyArray, Arr) == 0,",
        "static_assert(CSHARP2CUDA_OFFSETOF(WithEmptyArray, Tag) == 2,",
        "static_assert(sizeof(WithEmptyArray) == 3,",
        "static_assert(CSHARP2CUDA_OFFSETOF(ReverseWithEmptyArray, First) == 0,",
        "static_assert(CSHARP2CUDA_OFFSETOF(ReverseWithEmptyArray, Arr) == 1,",
        "static_assert(sizeof(ReverseWithEmptyArray) == 3,")]
    // CudaWCharAndSizeOfEmitExpectedTypesAndLayouts
    [InlineData(
        """
        struct Padded
        {
            public byte A;
            public double B;
            public byte C;
        }

        struct WithCLong
        {
            public byte A;
            public CLong B;
        }

        struct WithWChar
        {
            public byte A;
            public CudaWChar W;
        }

        [CudaDevice]
        static int Run(CudaWChar ch)
        {
            WithWChar holder = default;
            holder.W = ch;
            return CudaCalls.@sizeof<CLong>() +
                CudaCalls.@sizeof<CudaWChar>() +
                CudaCalls.@sizeof<Padded>() +
                CudaCalls.@sizeof<WithCLong>() +
                CudaCalls.@sizeof<WithWChar>();
        }

        [CudaGlobal]
        static void Kernel(Padded* p, WithCLong* l, WithWChar* w) { }
        """,
        "wchar_t ch",
        "wchar_t W;",
        "((int)sizeof(long))",
        "((int)sizeof(wchar_t))",
        "((int)sizeof(Padded))",
        "((int)sizeof(WithCLong))",
        "((int)sizeof(WithWChar))",
        "static_assert(sizeof(Padded) == 24,",
        "static_assert(sizeof(WithCLong) == 16,",
        "static_assert(sizeof(WithWChar) == 8,",
        "static_assert(alignof(WithWChar) == 4,",
        "static_assert(CSHARP2CUDA_OFFSETOF(WithWChar, W) == 4,")]
    // FuncNameEmitsReadOnlyArrayViewOverCudaFunc
    [InlineData(
        """
        [CudaDevice]
        static int Run()
        {
            var name = CudaCalls.__func__();
            return name.Length * 1000 + name[0];
        }
        """,
        "struct csharp2cuda_readonly_array_view",
        "csharp2cuda_readonly_array_view<unsigned char>((const unsigned char*)__func__, (int)(sizeof(__func__) - 1))")]
    // TemplateArgumentSupportsIntegerAndRecordStructParameters
    [InlineData(
        """
        record struct Pair(int A, int B);
        record struct Outer(Pair P, int Z);

        [CudaDevice]
        static int Inner([CudaTemplateArgument] int N, int x) => x + N;

        [CudaDevice]
        static unsafe int Scale([CudaTemplateArgument] int N, [CudaRestrict] int* ptr) => Inner(N, ptr[0] * N);

        [CudaDevice]
        static int WithDefault([CudaTemplateArgument] int N = 7) => N;

        [CudaDevice]
        static int SumPair([CudaTemplateArgument] Pair V) => V.A * 10 + V.B;

        [CudaDevice]
        static int SumOuter([CudaTemplateArgument] Outer V) => V.P.A * 100 + V.P.B * 10 + V.Z;

        [CudaDevice]
        static unsafe int Run(int* ptr) =>
            Scale(4, ptr) +
            WithDefault() +
            SumPair(new Pair(1, 2)) +
            SumPair(new Pair { B = 4, A = 3 }) +
            SumPair(default) +
            SumOuter(new Outer(new Pair(1, 2), 3));
        """,
        "template<int N>\n__device__ int Inner(int x);",
        "template<int N>\n__device__ int Scale(int* __restrict__ ptr);",
        "Inner<N>(",
        "Scale<4>(ptr)",
        "WithDefault<7>()",
        "template<Pair V>\n__device__ int SumPair();",
        "SumPair<Pair{1, 2}>()",
        "SumPair<Pair{3, 4}>()",
        "SumPair<Pair{}>()",
        "template<Outer V>\n__device__ int SumOuter();",
        "SumOuter<Outer{Pair{1, 2}, 3}>()")]
    // TemplateArgumentMapsRecordComponentsAnd64BitEnumDefaults
    [InlineData(
        """
        enum LongMode : long { Zero = 0 }
        enum ULongMode : ulong { Zero = 0 }
        record struct Weird(int A, int B)
        {
            public int A => 99;
            public int Extra;
        }

        [CudaDevice]
        static int ReadWeird([CudaTemplateArgument] Weird V) => V.B * 10 + V.Extra;

        [CudaDevice]
        static long ReadLong([CudaTemplateArgument] LongMode M) => (long)M;

        [CudaDevice]
        static ulong ReadULong([CudaTemplateArgument] ULongMode M) => (ulong)M;

        [CudaDevice]
        static int Run() =>
            ReadWeird(new Weird(1, 2)) +
            (int)ReadLong(default) +
            (int)ReadULong(default);
        """,
        "ReadWeird<Weird{2, 0}>()",
        "ReadLong<0LL>()",
        "ReadULong<0ull>()")]
    public void Translates(string members, params string[] expected) =>
        AssertContains(Translated(Transpile(members)), expected);

    [Theory]
    [InlineData("0")]
    [InlineData("-4")]
    [InlineData("3")]
    [InlineData("6")]
    public void CudaAlignRejectsInvalidByteCount(string bytes)
    {
        var result = Transpile($$"""
            [CudaAlign({{bytes}})]
            struct BadAligned
            {
                public int X;
            }

            [CudaDevice]
            static int Run() => CudaCalls.@sizeof<BadAligned>();
            """);

        AssertError(result, "CS2CUDA005");
    }

    [Fact]
    public void StaticAssertEmitsEscapedLiteralAndValidatesArguments()
    {
        var ok = Translated(Transpile("""
            [CudaDevice]
            static void Run()
            {
                const bool Ready = true;
                CudaCalls.static_assert(Ready, "size \"ok\"\n");
                CudaCalls.static_assert(message: "named", condition: true);
            }
            """));

        AssertContains(ok, "static_assert(true, \"size \\\"ok\\\"\\n\");", "static_assert(true, \"named\");");

        var falseAssert = Transpile("""
            [CudaDevice]
            static void Run()
            {
                CudaCalls.static_assert(false, "boom");
            }
            """);
        AssertError(falseAssert, "CS2CUDA005");

        var nonConstCond = Transpile("""
            [CudaDevice]
            static void Run(bool cond)
            {
                CudaCalls.static_assert(cond, "msg");
            }
            """);
        AssertError(nonConstCond, "CS2CUDA072");

        var nonConstMsg = Transpile("""
            private static string Msg = "msg";

            [CudaDevice]
            static void Run()
            {
                CudaCalls.static_assert(true, Msg);
            }
            """);
        AssertError(nonConstMsg, "CS2CUDA071");

        var nullMsg = Transpile("""
            [CudaDevice]
            static void Run()
            {
                CudaCalls.static_assert(true, "a\0b");
            }
            """);
        AssertError(nullMsg, "CS2CUDA071");
    }

    [Fact]
    public void LayoutTraitsEmitTypeTraitsHeaderAndVariableTemplates()
    {
        var cuda = Translated(Transpile("""
            struct First
            {
                public int A;
            }

            struct Second
            {
                public int B;
            }

            [CudaDevice]
            static int Run() =>
                (CudaCalls.is_standard_layout<First>() ? 10 : 0) +
                (CudaCalls.is_layout_compatible<First, Second>() ? 1 : 0);
            """));

        AssertContains(cuda,
            "#include <type_traits>",
            "std::is_standard_layout_v<First>",
            "std::is_layout_compatible_v<First, Second>");
        Assert.DoesNotContain("std::is_standard_layout_v<First>()", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("std::is_layout_compatible_v<First, Second>()", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TemplateArgumentRejectsNonConstantAndInvalidUsage()
    {
        var nonConstInt = Transpile("""
            [CudaDevice]
            static int Scale([CudaTemplateArgument] int N, int x) => x * N;

            [CudaDevice]
            static int Run(int x) => Scale(x, x);
            """);
        AssertError(nonConstInt, "CS2CUDA072");

        var nonConstStruct = Transpile("""
            record struct Pair(int A, int B);

            [CudaDevice]
            static int SumPair([CudaTemplateArgument] Pair V) => V.A + V.B;

            [CudaDevice]
            static int Run(int x) => SumPair(new Pair(x, 2));
            """);
        AssertError(nonConstStruct, "CS2CUDA072");

        var onGlobal = Transpile("""
            [CudaGlobal]
            static void Run([CudaTemplateArgument] int N) { }
            """);
        AssertError(onGlobal, "CS2CUDA005");

        var onRef = Transpile("""
            [CudaDevice]
            static int Run([CudaTemplateArgument] ref int N) => N;
            """);
        AssertError(onRef, "CS2CUDA005");
    }

    [Fact]
    public void TemplateArgumentRejectsNonFiniteFloatNegativeZeroAndExplicitStruct()
    {
        var nonFiniteFloat = Transpile("""
            [CudaDevice]
            static float Identity([CudaTemplateArgument] float F) => F;

            [CudaDevice]
            static float Run() => Identity(float.NaN) + Identity(-0.0f);
            """);
        AssertError(nonFiniteFloat, "CS2CUDA072");
        Assert.Equal(2, nonFiniteFloat.Diagnostics.Count(static d => string.Equals(d.Id, "CS2CUDA072", StringComparison.Ordinal)));

        var nonFiniteDouble = Transpile("""
            [CudaDevice]
            static double Identity([CudaTemplateArgument] double D) => D;

            [CudaDevice]
            static double Run() => Identity(double.PositiveInfinity) + Identity(-0.0);
            """);
        AssertError(nonFiniteDouble, "CS2CUDA072");
        Assert.Equal(2, nonFiniteDouble.Diagnostics.Count(static d => string.Equals(d.Id, "CS2CUDA072", StringComparison.Ordinal)));

        var explicitStruct = Transpile("""
            [StructLayout(LayoutKind.Explicit)]
            struct ExplicitS
            {
                [FieldOffset(0)] public int A;
                [FieldOffset(0)] public float B;
            }

            [CudaDevice]
            static int Read([CudaTemplateArgument] ExplicitS V) => V.A;

            [CudaDevice]
            static int Run() => Read(default);
            """);
        AssertError(explicitStruct, "CS2CUDA005");
    }

    [Fact]
    public void ExternalStructOnlyReferencedInSizeOfAndTraitIsDiscovered()
    {
        var source = Stubs + """

            struct ExternalPadded
            {
                public byte A;
                public double B;
            }

            [TranspileToCUDA]
            internal static class Module
            {
                [CudaDevice]
                static int Run() =>
                    CudaCalls.@sizeof<ExternalPadded>() +
                    (CudaCalls.is_standard_layout<ExternalPadded>() ? 1 : 0);
            }
            """;

        var cuda = Translate(source, new CudaTranspilationOptions
        {
            EmitLineDirectives = false
        });
        AssertContains(cuda,
            "struct ExternalPadded",
            "unsigned char A;",
            "double B;",
            "((int)sizeof(ExternalPadded))",
            "std::is_standard_layout_v<ExternalPadded>");
    }

    private static CudaTranspilationResult Transpile(string members)
    {
        var source = Stubs + $$"""

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                {{members}}
            }
            """;
        return CudaTestCompiler.Transpile(source, new CudaTranspilationOptions
        {
            EmitLineDirectives = false
        });
    }

    private static void AssertError(CudaTranspilationResult result, string expectedId)
    {
        Assert.False(result.Succeeded);
        Assert.DoesNotContain(
            result.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                !diagnostic.Id.StartsWith("CS2CUDA", StringComparison.Ordinal));
        Assert.Contains(
            result.Diagnostics,
            diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                string.Equals(diagnostic.Id, expectedId, StringComparison.Ordinal));
    }
}
