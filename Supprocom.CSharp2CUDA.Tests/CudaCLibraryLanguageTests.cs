using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven "test" row from the C++ language feature table (library calls listed on the language page).
public sealed class CudaCLibraryLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "memcpy_memset"
    ];

    public static TheoryData<string, int, int, long, string> Cases() => new()
    {
        {
            "memcpy_memset", 0, 0, 119,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> c = stackalloc int[3] { 1, 2, 3 }; System.Span<int> d = stackalloc int[3]; c.CopyTo(d); d.Slice(2).Fill(-1); return d[0] * 100 + d[1] * 10 + d[2]; }
            """
        }
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);

    [Fact]
    public void NewArrayAndDeleteArrayEmitCudaNewAndDelete()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            namespace Supprocom.CSharp2CUDA.Functions
            {
                [AttributeUsage(AttributeTargets.All)]
                public sealed class CudaNameAttribute(string name) : Attribute
                {
                    public string Name { get; } = name;
                }

                public static class CudaCalls
                {
                    [CudaName("new")]
                    public static Span<T> new_array<T>(int n) where T : unmanaged => default;

                    [CudaName("delete[]")]
                    public static void delete_array<T>(Span<T> block) where T : unmanaged { }
                }
            }

            [TranspileToCUDA]
            public static unsafe class HeapModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, int n)
                {
                    Span<int> buf = CudaCalls.new_array<int>(n);
                    buf[0] = 42;
                    output[0] = buf[0];
                    CudaCalls.delete_array(buf);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("new int[n]", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_view<int>(new int[n], n, false)", result.Source, StringComparison.Ordinal);
        Assert.Contains("asm volatile(\"trap;\");", result.Source, StringComparison.Ordinal);
        Assert.Contains("delete[] ((buf).data)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RuntimeStackAllocSpanEmitsAllocaTrapAndZeroInit()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class StackModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, int n)
                {
                    Span<int> buf = stackalloc int[n];
                    buf[0] = 73;
                    output[0] = buf[0];
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <alloca.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("< 0)", result.Source, StringComparison.Ordinal);
        Assert.Contains("asm volatile(\"trap;\");", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int*)alloca(", result.Source, StringComparison.Ordinal);
        Assert.Contains("sizeof(int)", result.Source, StringComparison.Ordinal);
        Assert.Contains("memset(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_view<int>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RuntimeStackAllocPointerEmitsAllocaAndTrap()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class StackPtrModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, int n)
                {
                    int* p = stackalloc int[n];
                    p[0] = 7;
                    output[0] = p[0];
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <alloca.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("asm volatile(\"trap;\");", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int*)alloca(", result.Source, StringComparison.Ordinal);
        Assert.Contains("sizeof(int)", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* p = ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RuntimeStackAllocInsideLoopIsRefusedWithCs2Cuda005()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class StackLoopModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, int n)
                {
                    for (int i = 0; i < 2; i++)
                    {
                        Span<int> buf = stackalloc int[n];
                        output[i] = buf[0];
                    }
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void VolatileReadAndWriteEmitVolatilePointerAccess()
    {
        const string source = """
            using System.Threading;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class VolatileModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data, int* output)
                {
                    int x = Volatile.Read(ref data[0]);
                    Volatile.Write(ref data[0], x + 1);
                    output[0] = Volatile.Read(ref data[0]);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("int volatile*", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Utf8StringLiteralEmitsStaticConstByteArrayAndReadOnlyView()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class Utf8Module
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    ReadOnlySpan<byte> text = "hé"u8;
                    ReadOnlySpan<byte> empty = ""u8;
                    output[0] = text.Length * 1000 + text[1] + empty.Length;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("static const unsigned char ", result.Source, StringComparison.Ordinal);
        Assert.Contains("[3] = { 0x68, 0xc3, 0xa9 };", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_readonly_array_view<unsigned char>(", result.Source, StringComparison.Ordinal);
        Assert.Contains(", 3, false)", result.Source, StringComparison.Ordinal);
        Assert.Contains("[1] = { 0 };", result.Source, StringComparison.Ordinal);
        Assert.Contains(", 0, false)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StaticReadOnlyScalarEmitsInitializedConstantAndSkipsNonConstant()
    {
        const string okSource = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class StaticReadOnlyModule
            {
                private static readonly int Scale = 42;
                private static readonly int Dynamic = Compute();

                private static int Compute() => 7;

                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    output[0] = Scale;
                }
            }
            """;
        var ok = CudaTestCompiler.Transpile(okSource, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(ok.Succeeded, string.Join(Environment.NewLine, ok.Diagnostics));
        Assert.Contains("__constant__ int StaticReadOnlyModule_Scale = 42;", ok.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__ int StaticReadOnlyModule_Dynamic", ok.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StaticReadOnlyScalarsQualifyNamesAndSkipStaticCtorAndNonConstantFloats()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class QualifiedReadOnlyModule
            {
                public struct FirstGroup
                {
                    public static readonly int Factor = 2;
                    public int Dummy;
                }

                public struct SecondGroup
                {
                    public static readonly int Factor = 3;
                    public int Dummy;
                }

                private static readonly double NegZero = -0.0;
                private static readonly float NanValue = float.NaN;
                private static readonly double InfValue = double.PositiveInfinity;

                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    output[0] = FirstGroup.Factor + SecondGroup.Factor;
                }
            }

            [TranspileToCUDA]
            public static class WithStaticCtor
            {
                public static readonly int Value = 5;

                static WithStaticCtor()
                {
                    Value = 9;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__constant__ int QualifiedReadOnlyModule_FirstGroup_Factor = 2;", result.Source, StringComparison.Ordinal);
        Assert.Contains("__constant__ int QualifiedReadOnlyModule_SecondGroup_Factor = 3;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("NegZero", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("NanValue", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("InfValue", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("WithStaticCtor_Value", result.Source, StringComparison.Ordinal);
    }
}
