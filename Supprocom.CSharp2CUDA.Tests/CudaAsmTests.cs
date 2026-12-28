using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaAsmTests
{
    private static CudaTranspilationResult TranspileModule(string members) =>
        CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class M
            {
                {{members}}
            }
            """);

    [Fact]
    public void Row1OutputAndInputsEmitInOrderWithDereferencedOutput()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("add.u32 %0, %1, %2;")]
            private static void F(
                [CudaAsmOperand("=r")] out uint d,
                [CudaAsmOperand("r")] uint a,
                [CudaAsmOperand("r")] uint b) => d = a + b;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                uint d;
                F(out d, 1u, 2u);
                o[0] = d;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm(\"add.u32 %0, %1, %2;\" : \"=r\"(*d) : \"r\"(a), \"r\"(b));", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2InputsDeclaredBeforeOutputStillEmitOutputsFirst()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("add.u32 %0, %1, %2;")]
            private static void F(
                [CudaAsmOperand("r")] uint a,
                [CudaAsmOperand("r")] uint b,
                [CudaAsmOperand("=r")] out uint d) => d = a + b;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                uint d;
                F(1u, 2u, out d);
                o[0] = d;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm(\"add.u32 %0, %1, %2;\" : \"=r\"(*d) : \"r\"(a), \"r\"(b));", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3VolatileWithoutOperandsOmitsAllColons()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("membar.gl;", Volatile = true)]
            private static void F() { }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                F();
                o[0] = 0u;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm volatile(\"membar.gl;\");", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row4VolatileWithClobberOnlyEmitsThreeColonSeparators()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("membar.gl;", Volatile = true, Clobbers = new[] { "memory" })]
            private static void F() { }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                F();
                o[0] = 0u;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm volatile(\"membar.gl;\" : : : \"memory\");", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5SingleInputOnlyKeepsEmptyOutputSection()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("t %0;")]
            private static void F([CudaAsmOperand("r")] uint a) => _ = a;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                F(o[0]);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm(\"t %0;\" : : \"r\"(a));", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6ReadWriteConstraintOnRefDereferencesParameter()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("t %0;")]
            private static void F([CudaAsmOperand("+r")] ref uint x) => x++;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                uint x = o[0];
                F(ref x);
                o[0] = x;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm(\"t %0;\" : \"+r\"(*x));", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row7TemplateEscapesNewlinesQuotesBackslashesAndTabs()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("a\nb \"q\" \\\t\0\b\f\v")]
            private static void F() { }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                F();
                o[0] = 0u;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asm(\"a\\nb \\\"q\\\" \\\\\\t\\0\\b\\f\\v\");", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row8OutputConstraintOnByValueParameterReportsCS2CUDA070()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("t %0;")]
            private static void F([CudaAsmOperand("=r")] uint d) => _ = d;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                F(o[0]);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA070");
    }

    [Fact]
    public void Row9ParameterWithoutOperandConstraintReportsCS2CUDA070()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("t %0;")]
            private static void F([CudaAsmOperand("=r")] out uint d, uint a)
            {
                d = a;
            }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                uint d;
                F(out d, o[0]);
                o[0] = d;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA070");
    }

    [Fact]
    public void Row10NonVoidAsmMethodReportsCS2CUDA070()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("t;")]
            private static uint F() => 0u;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                o[0] = F();
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA070");
    }

    [Fact]
    public void Row11CSharpBodyIsNotTranslatedOrDiagnosed()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("add.u32 %0, %1, %2;")]
            private static void F(
                [CudaAsmOperand("=r")] out uint d,
                [CudaAsmOperand("r")] uint a,
                [CudaAsmOperand("r")] uint b)
            {
                d = a + b;
            }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                uint d;
                F(out d, 1u, 2u);
                o[0] = d;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var start = result.Source.IndexOf("__device__ void F(", StringComparison.Ordinal);
        start = result.Source.IndexOf("__device__ void F(", start + 1, StringComparison.Ordinal);
        var end = result.Source.IndexOf('}', start);
        var body = result.Source[start..end];
        Assert.DoesNotContain("+", body, StringComparison.Ordinal);
    }

    [Fact]
    public void Row12PointerInputConstraintPassesPointerByValue()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaAsm("ld.u32 %0, [%1];")]
            private static void F(
                [CudaAsmOperand("=r")] out uint d,
                [CudaAsmOperand("l")] uint* p) => d = *p;

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                uint d;
                F(out d, o);
                o[0] = d;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("\"l\"(p)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void EmptyClobberAndNonStaticAsmReportCS2CUDA070()
    {
        var emptyClobber = TranspileModule("""
            [CudaDevice, CudaAsm("membar.gl;", Clobbers = new[] { "" })]
            private static void F() { }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                F();
                o[0] = 0u;
            }
            """);
        CudaTestCompiler.AssertRefused(emptyClobber, "CS2CUDA070");

        var nonStatic = TranspileModule("""
            public struct S
            {
                [CudaDevice, CudaAsm("membar.gl;")]
                public void F() { }
            }

            [CudaGlobal(Name = "k")]
            public static void K(uint* o)
            {
                S s = default;
                s.F();
                o[0] = 0u;
            }
            """);
        CudaTestCompiler.AssertRefused(nonStatic, "CS2CUDA070");
    }
}
