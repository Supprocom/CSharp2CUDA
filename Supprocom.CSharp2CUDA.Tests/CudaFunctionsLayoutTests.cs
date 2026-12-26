using Microsoft.CodeAnalysis;
using Xunit;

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

    [Fact]
    public void CudaAlignEmitsCudaAlignQualifierAndUpdatesLayout()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        Assert.Contains("struct __align__(16) Aligned16", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct __align__(16) EmptyAligned16", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(Aligned16))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(EmptyAligned16))", result.Source, StringComparison.Ordinal);

        var aligned = FindStruct(result.Manifest.Structs, "Aligned16");
        Assert.Equal(16, aligned.Size);
        Assert.Equal(16, aligned.Alignment);

        var emptyAligned = FindStruct(result.Manifest.Structs, "EmptyAligned16");
        Assert.Equal(16, emptyAligned.Size);
        Assert.Equal(16, emptyAligned.Alignment);
    }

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
    public void CudaNoUniqueAddressEmitsAttributeAndZeroSizesEmptyMembers()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        Assert.Contains("[[no_unique_address]] Empty Tag;", result.Source, StringComparison.Ordinal);
        Assert.Contains("[[no_unique_address]] Empty First;", result.Source, StringComparison.Ordinal);
        Assert.Contains("[[no_unique_address]] Empty Second;", result.Source, StringComparison.Ordinal);
        Assert.Contains("[[no_unique_address]] NonEmpty First;", result.Source, StringComparison.Ordinal);

        var holder = FindStruct(result.Manifest.Structs, "Holder");
        Assert.Equal(4, holder.Size);
        Assert.Equal(4, holder.Alignment);
        Assert.Equal(0, FindField(holder, "Value").Offset);

        var twoTags = FindStruct(result.Manifest.Structs, "TwoTags");
        Assert.Equal(2, twoTags.Size);
        Assert.Equal(1, twoTags.Alignment);
        Assert.Equal(0, FindField(twoTags, "First").Offset);
        Assert.Equal(1, FindField(twoTags, "Second").Offset);

        var withNonEmpty = FindStruct(result.Manifest.Structs, "WithNonEmpty");
        Assert.Equal(8, withNonEmpty.Size);
        Assert.Equal(4, withNonEmpty.Alignment);
    }

    [Fact]
    public void CudaNoUniqueAddressTracksRegularNestedAndTrailingEmptySubobjects()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        var regular = FindStruct(result.Manifest.Structs, "RegularThenEmpty");
        Assert.Equal(2, regular.Size);
        Assert.Equal(0, FindField(regular, "First").Offset);
        Assert.Equal(1, FindField(regular, "Second").Offset);

        var outer = FindStruct(result.Manifest.Structs, "Outer");
        Assert.Equal(4, FindField(outer, "Second").Offset);

        var afterInt = FindStruct(result.Manifest.Structs, "AfterInt");
        Assert.Equal(4, FindField(afterInt, "Tag").Offset);
    }

    [Fact]
    public void CudaNoUniqueAddressAvoidsConflictsForReverseOrderAndInlineArrays()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        var reverse = FindStruct(result.Manifest.Structs, "Reverse");
        Assert.Equal(0, FindField(reverse, "First").Offset);
        Assert.Equal(4, FindField(reverse, "Second").Offset);
        Assert.Equal(8, reverse.Size);

        var revEmpty = FindStruct(result.Manifest.Structs, "RevEmpty");
        Assert.Equal(0, FindField(revEmpty, "First").Offset);
        Assert.Equal(1, FindField(revEmpty, "Second").Offset);
        Assert.Equal(2, revEmpty.Size);

        var withArray = FindStruct(result.Manifest.Structs, "WithEmptyArray");
        Assert.Equal(0, FindField(withArray, "Arr").Offset);
        Assert.Equal(2, FindField(withArray, "Tag").Offset);
        Assert.Equal(3, withArray.Size);

        var reverseWithArray = FindStruct(result.Manifest.Structs, "ReverseWithEmptyArray");
        Assert.Equal(0, FindField(reverseWithArray, "First").Offset);
        Assert.Equal(1, FindField(reverseWithArray, "Arr").Offset);
        Assert.Equal(3, reverseWithArray.Size);
    }

    [Fact]
    public void CudaWCharAndSizeOfEmitExpectedTypesAndLayouts()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        Assert.Contains("wchar_t ch", result.Source, StringComparison.Ordinal);
        Assert.Contains("wchar_t W;", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(long))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(wchar_t))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(Padded))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(WithCLong))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(WithWChar))", result.Source, StringComparison.Ordinal);

        Assert.Equal(24, FindStruct(result.Manifest.Structs, "Padded").Size);
        Assert.Equal(16, FindStruct(result.Manifest.Structs, "WithCLong").Size);
        var withWChar = FindStruct(result.Manifest.Structs, "WithWChar");
        Assert.Equal(8, withWChar.Size);
        Assert.Equal(4, withWChar.Alignment);
        Assert.Equal(4, FindField(withWChar, "W").Offset);
    }

    [Fact]
    public void StaticAssertEmitsEscapedLiteralAndValidatesArguments()
    {
        var ok = Transpile("""
            [CudaDevice]
            static void Run()
            {
                const bool Ready = true;
                CudaCalls.static_assert(Ready, "size \"ok\"\n");
                CudaCalls.static_assert(message: "named", condition: true);
            }
            """);

        AssertSucceeded(ok);
        Assert.Contains("static_assert(true, \"size \\\"ok\\\"\\n\");", ok.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(true, \"named\");", ok.Source, StringComparison.Ordinal);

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
    public void FuncNameEmitsReadOnlyArrayViewOverCudaFunc()
    {
        var result = Transpile("""
            [CudaDevice]
            static int Run()
            {
                var name = CudaCalls.__func__();
                return name.Length * 1000 + name[0];
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("struct csharp2cuda_readonly_array_view", result.Source, StringComparison.Ordinal);
        Assert.Contains(
            "csharp2cuda_readonly_array_view<unsigned char>((const unsigned char*)__func__, (int)(sizeof(__func__) - 1))",
            result.Source,
            StringComparison.Ordinal);
    }

    [Fact]
    public void LayoutTraitsEmitTypeTraitsHeaderAndVariableTemplates()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <type_traits>", result.Source, StringComparison.Ordinal);
        Assert.Contains("std::is_standard_layout_v<First>", result.Source, StringComparison.Ordinal);
        Assert.Contains("std::is_layout_compatible_v<First, Second>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("std::is_standard_layout_v<First>()", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("std::is_layout_compatible_v<First, Second>()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TemplateArgumentSupportsIntegerAndRecordStructParameters()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        Assert.Contains("template<int N>\n__device__ int Inner(int x);", result.Source, StringComparison.Ordinal);
        Assert.Contains("template<int N>\n__device__ int Scale(int* __restrict__ ptr);", result.Source, StringComparison.Ordinal);
        Assert.Contains("Inner<N>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Scale<4>(ptr)", result.Source, StringComparison.Ordinal);
        Assert.Contains("WithDefault<7>()", result.Source, StringComparison.Ordinal);
        Assert.Contains("template<Pair V>\n__device__ int SumPair();", result.Source, StringComparison.Ordinal);
        Assert.Contains("SumPair<Pair{1, 2}>()", result.Source, StringComparison.Ordinal);
        Assert.Contains("SumPair<Pair{3, 4}>()", result.Source, StringComparison.Ordinal);
        Assert.Contains("SumPair<Pair{}>()", result.Source, StringComparison.Ordinal);
        Assert.Contains("template<Outer V>\n__device__ int SumOuter();", result.Source, StringComparison.Ordinal);
        Assert.Contains("SumOuter<Outer{Pair{1, 2}, 3}>()", result.Source, StringComparison.Ordinal);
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
    public void TemplateArgumentMapsRecordComponentsAnd64BitEnumDefaults()
    {
        var result = Transpile("""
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
            """);

        AssertSucceeded(result);
        Assert.Contains("ReadWeird<Weird{2, 0}>()", result.Source, StringComparison.Ordinal);
        Assert.Contains("ReadLong<0LL>()", result.Source, StringComparison.Ordinal);
        Assert.Contains("ReadULong<0ull>()", result.Source, StringComparison.Ordinal);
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

        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions
        {
            EmitLineDirectives = false,
            NewLine = "\n"
        });
        AssertSucceeded(result);
        Assert.Contains("struct ExternalPadded", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)sizeof(ExternalPadded))", result.Source, StringComparison.Ordinal);
        Assert.Contains("std::is_standard_layout_v<ExternalPadded>", result.Source, StringComparison.Ordinal);
        Assert.Equal(16, FindStruct(result.Manifest.Structs, "ExternalPadded").Size);
    }

    private static CudaTranspilationResult Transpile(string members)
    {
        var source = Stubs + $$"""

            [TranspileToCUDA]
            internal static class Module
            {
                {{members}}
            }
            """;
        return CudaTestCompiler.Transpile(source, new CudaTranspilationOptions
        {
            EmitLineDirectives = false,
            NewLine = "\n"
        });
    }

    private static void AssertSucceeded(CudaTranspilationResult result) =>
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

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

    private static CudaManifestStruct FindStruct(IEnumerable<CudaManifestStruct> structs, string name)
    {
        foreach (var candidate in structs)
        {
            if (string.Equals(candidate.CudaName, name, StringComparison.Ordinal))
                return candidate;
        }
        throw new InvalidOperationException($"Struct '{name}' was not found in manifest.");
    }

    private static CudaManifestField FindField(CudaManifestStruct structure, string name)
    {
        foreach (var candidate in structure.Fields)
        {
            if (string.Equals(candidate.Name, name, StringComparison.Ordinal))
                return candidate;
        }
        throw new InvalidOperationException($"Field '{name}' was not found on struct '{structure.CudaName}'.");
    }
}
