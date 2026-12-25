using System.Collections.Immutable;
using System.Reflection;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Fields and auto-properties are stored in one sequence; the device structure must have the bytes where .NET has them.
public sealed unsafe class CudaStructOrderTests
{
    private const int Count = 5;
    private const int Bytes = 1024;

    public static TheoryData<string> Shapes => new() { "Mixed", "Alternating", "Packed", "Nested", "Positional" };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void LayoutHasTheSizeAndOffsetsOfDotNet(string shape)
    {
        var compilation = CudaTestCompiler.CreateCompilation(Source(shape));
        var assembly = Load(compilation);
        var type = assembly.GetType("S")!;
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var units = compilation.SyntaxTrees.Single().GetRoot().DescendantNodes().OfType<ClassDeclarationSyntax>()
            .Where(static unit => string.Equals(unit.Identifier.ValueText, "Module", StringComparison.Ordinal))
            .ToArray();
#pragma warning restore HLQ005
        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();

        var plan = CudaEmissionPlan.Create(compilation, units, diagnostics);

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var layout = plan.Structs.Single(static item => string.Equals(item.Symbol.Name, "S", StringComparison.Ordinal)).Layout;
#pragma warning restore HLQ005
        Assert.NotNull(layout);
        var size = (int)typeof(Unsafe).GetMethod(nameof(Unsafe.SizeOf))!.MakeGenericMethod(type).Invoke(null, null)!;
        Assert.Equal(size, layout.Size);
        var expected = new List<string>();
        foreach (var method in assembly.GetType("Cpu")!.GetMethods(BindingFlags.Public | BindingFlags.Static)
                     .Where(static method => method.Name.StartsWith("Offset_", StringComparison.Ordinal)))
        {
            var memory = new byte[Bytes];
            fixed (byte* bytes = memory)
            {
                var offset = (int)method.Invoke(null, [Pointer.Box(bytes, type.MakePointerType())])!;
                expected.Add($"{method.Name["Offset_".Length..]}={offset}");
            }
        }
        var actual = layout.Fields.Select(static field => $"{field.Member.Symbol.Name}={field.Offset}");
        Assert.Equal(expected.Order(StringComparer.Ordinal), actual.Order(StringComparer.Ordinal));
    }

    [CudaTheory]
    [MemberData(nameof(Shapes))]
    public void CudaReadsWhatCSharpWroteAndCSharpReadsWhatCudaWrote(string shape)
    {
        var compilation = CudaTestCompiler.CreateCompilation(Source(shape));
        var assembly = Load(compilation);
        var type = assembly.GetType("S")!.MakePointerType();
        var fill = assembly.GetType("Module")!.GetMethod("Fill")!;
        var read = assembly.GetType("Module")!.GetMethod("Read")!;
        var written = new byte[Bytes];
        var expected = new long[Count];
        fixed (byte* bytes = written)
        {
            for (var index = 0; index < Count; index++)
            {
                fill.Invoke(null, [Pointer.Box(bytes, type), index]);
                expected[index] = (long)read.Invoke(null, [Pointer.Box(bytes, type), index])!;
            }
        }
        var result = CudaTestCompiler.Transpile(compilation);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var fromCSharp = runtime.Allocate<byte>(written);
        var fromCuda = runtime.Allocate<byte>(new byte[Bytes]);
        var output = runtime.Allocate<long>(new long[Count]);
        try
        {
            runtime.Launch("r", 1, Count, 0, fromCSharp, output, Count);
            Assert.Equal(expected, runtime.Read<long>(output, Count));

            runtime.Launch("w", 1, Count, 0, fromCuda, Count);
            var device = runtime.Read<byte>(fromCuda, Bytes);
            fixed (byte* bytes = device)
            {
                for (var index = 0; index < Count; index++)
                    Assert.Equal(expected[index], (long)read.Invoke(null, [Pointer.Box(bytes, type), index])!);
            }
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(fromCuda);
            runtime.Free(fromCSharp);
        }
    }

    // A tuple has no layout: that is reported where a layout is needed, and nowhere else.
    [Theory]
    [InlineData("", "S* p, int* o", "o[0] = p->A;", true)]
    [InlineData("", "int* o", "S s = default; s.A = 3; o[0] = s.A;", false)]
    [InlineData("", "int* o", "Outer s = default; s.In.A = 3; o[0] = s.In.A;", false)]
    [InlineData("[StructLayout(LayoutKind.Sequential, Pack = 1)]", "int* o", "S s = default; s.A = 3; o[0] = s.A;", true)]
    [InlineData("[StructLayout(LayoutKind.Sequential, Size = 64)]", "int* o", "S s = default; s.A = 3; o[0] = s.A;", true)]
    public void TranspileReportsAMissingLayoutOnlyWhereItIsNeeded(string attribute, string parameters, string body, bool reported)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            {{attribute}}
            public struct S { public int A; public (int, int) Pair { get; set; } }

            public struct Outer { public S In; }

            [TranspileToCUDA]
            public static unsafe class Module
            {
                [CudaGlobal(Name = "k")]
                static void K({{parameters}}) { {{body}} }
            }
            """);

        var missing = result.Diagnostics.Where(static diagnostic =>
            diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture)
                .Contains("uses an unsupported field type", StringComparison.Ordinal));
        if (reported)
        {
            Assert.False(result.Succeeded);
            Assert.NotEmpty(missing);
        }
        else
        {
            Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        }
    }

    // NVRTC has no <stddef.h>. The offsets of a struct in a kernel's signature are asserted without it.
    private const string StructPointerKernel = """
        using Supprocom.CSharp2CUDA;

        public struct Entry { public int Kind; public long Value; }

        [TranspileToCUDA]
        public static unsafe class Module
        {
            [CudaGlobal(Name = "k")]
            static void K(Entry* entry, long* output) { output[0] = entry->Value + entry->Kind; }
        }
        """;

    [Fact]
    public void TranspileAssertsOffsetsWithoutAHeaderThatNvrtcLacks()
    {
        var result = CudaTestCompiler.Transpile(StructPointerKernel);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("#include <stddef.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(CSHARP2CUDA_OFFSETOF(Entry, Value) == 8", result.Source, StringComparison.Ordinal);
    }

    [CudaFact]
    public void CudaCompilesTheOffsetAssertions()
    {
        var result = CudaTestCompiler.Transpile(StructPointerKernel);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

        using var runtime = CudaTestRuntime.Create(result.Source);
    }

    // Members that Pack = 1 leaves at addresses their types do not allow. One test per access: the device error spoils the process.
    [CudaFact]
    public void CudaReadsAMisalignedMember() => PackedMatches("return all[i].B + all[i].C + all[i].D;");

    [CudaFact]
    public void CudaWritesAMisalignedMember() => PackedMatches("all[i].B = i + 7000000000L; all[i].D = i + 5; return 1;");

    [CudaFact]
    public void CudaCompoundWritesAMisalignedMember() => PackedMatches("all[i].B += 5; all[i].D *= 3; return 1;");

    [CudaFact]
    public void CudaIncrementsAMisalignedMember() => PackedMatches("long r = all[i].B++; ++all[i].D; all[i].C++; return r;");

    [CudaFact]
    public void CudaWritesAMisalignedMemberThroughAPointer() =>
        PackedMatches("Packed* p = all + i; p->B = p->B + 9; p->D = 4; return p->B + p->D;");

    [CudaFact]
    public void CudaPassesAMisalignedMemberByRef() => PackedMatches("Add(ref all[i].B); return all[i].B;", refused: true);

    // An in argument is a copy where the callee writes nothing and returns no address.
    [CudaFact]
    public void CudaPassesAMisalignedMemberByIn() =>
        PackedMatches("return Twice(in all[i].B); static long Twice(in long v) => v * 2;");

    // So is the instance of such a readonly member.
    [CudaFact]
    public void CudaCallsAReadonlyMethodOnAPackedInnerStruct() => PackedMatches("return all[i].In.Sum();");

    [CudaFact]
    public void CudaCallsAMethodOnAPackedInnerStruct() => PackedMatches("all[i].In.Bump(); return all[i].In.Sum();", refused: true);

    // A refused case takes a pointer to a misaligned member that the callee writes through: it must be CS2CUDA005. Where
    // it is translated instead, the failure says whether the values were C#'s.
    private static void PackedMatches(string body, bool refused = false)
    {
        var compilation = CreatePackedCompilation(body);
        var assembly = Load(compilation);
        var type = assembly.GetType("Packed")!.MakePointerType();
        var run = assembly.GetType("Module")!.GetMethod("Run")!;
        var initial = new byte[Bytes];
        for (var index = 0; index < initial.Length; index++)
            initial[index] = (byte)((index * 31 + 5) % 97);
        var managed = (byte[])initial.Clone();
        var expected = new long[Count];
        fixed (byte* bytes = managed)
        {
            for (var index = 0; index < Count; index++)
                expected[index] = (long)run.Invoke(null, [Pointer.Box(bytes, type), index])!;
        }
        var result = CudaTestCompiler.Transpile(compilation);
        if (refused && !result.Succeeded)
        {
            Assert.All(result.Diagnostics, static item => Assert.Equal("CS2CUDA005", item.Id));
            return;
        }
        Assert.True(result.Succeeded, "REFUSED " + string.Join(Environment.NewLine, result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var memory = runtime.Allocate<byte>(initial);
        var output = runtime.Allocate<long>(new long[Count]);
        runtime.Launch("k", 1, Count, 0, memory, output, Count);
        var actual = runtime.Read<long>(output, Count);
        Assert.True(
            expected.AsSpan().SequenceEqual(actual),
            $"VALUE C# {string.Join(",", expected)} GPU {string.Join(",", actual)}");
        var device = runtime.Read<byte>(memory, Bytes);
        var first = 0;
        while (first < Bytes && managed[first] == device[first])
            first++;
        Assert.True(first == Bytes, first < Bytes ? $"MEMORY byte {first}: C# {managed[first]} GPU {device[first]}" : string.Empty);
        Assert.False(refused, "ACCEPTED, and the values and the memory are C#'s; this form is to be refused");
    }

    private static Microsoft.CodeAnalysis.CSharp.CSharpCompilation CreatePackedCompilation(string body)
    {
        // A version without struct methods refuses a module that declares one, so only the cases that call them do.
        var methods = body.Contains(".In.", StringComparison.Ordinal)
            ? "public void Bump() { X++; Y += 3; } public readonly long Sum() => X + Y;"
            : string.Empty;
        return CudaTestCompiler.CreateCompilation($$"""
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [StructLayout(LayoutKind.Sequential, Pack = 1)]
            public struct PackedInner
            {
                public byte X;
                public byte Z;
                public long Y;
                {{methods}}
            }

            [StructLayout(LayoutKind.Sequential, Pack = 1)]
            public struct Packed
            {
                public byte A;
                public long B;
                public short C;
                public int D;
                public PackedInner In;
            }

            [TranspileToCUDA]
            public static unsafe class Module
            {
                static void Add(ref long v) => v += 11;
                public static long Run(Packed* all, int i) { {{body}} }

                [CudaGlobal(Name = "k")]
                static void K(Packed* all, long* output, int n)
                {
                    int i = Cuda.ThreadIdx.X;
                    if (i < n) output[i] = Run(all, i);
                }
            }
            """);
    }

    private static Assembly Load(Microsoft.CodeAnalysis.CSharp.CSharpCompilation compilation)
    {
        using var image = new MemoryStream();
        var emit = compilation.Emit(image);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics));
        return Assembly.Load(image.ToArray());
    }

    private const string ModuleTemplate = """
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            {{declaration}}

            [TranspileToCUDA]
            public static unsafe class Module
            {
                static long M(long a, long v) => a * 1000003 + v;

                public static void Fill(S* all, int i) { S* p = all + i; {{fill}} }

                public static long Read(S* all, int i) { S* p = all + i; return {{sum}}; }

                [CudaGlobal(Name = "w")]
                static void Write(byte* memory, int n)
                {
                    int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                    if (i < n) Fill((S*)memory, i);
                }

                [CudaGlobal(Name = "r")]
                static void Load(byte* memory, long* output, int n)
                {
                    int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                    if (i < n) output[i] = Read((S*)memory, i);
                }
            }

            public static unsafe class Cpu
            {
                static int First(S* p)
                {
                    byte* bytes = (byte*)p;
                    int offset = 0;
                    while (bytes[offset] == 0) offset++;
                    return offset;
                }

                {{offsets}}
            }
            """;

    // Offset_name returns where .NET keeps that member: the address of a field, or the first byte a property's setter changes.
    private static (string Declaration, string Fill, string Sum, string Offsets) Shape(string shape) =>
        shape switch
        {
            "Mixed" => (
                "public struct S { public int A { get; set; } public long B; public byte C { get; set; } public int D; }",
                "p->A = i + 1; p->B = i * 100000000000L + 2; p->C = (byte)(i + 3); p->D = i + 4;",
                "M(M(M(p->A, p->B), p->C), p->D)",
                Set("A", "-1") + Address("B") + Set("C", "255") + Address("D")),
            "Alternating" => (
                "public struct S { public byte A; public long B { get; set; } public short C; public double D { get; set; } public byte E { get; set; } }",
                "p->A = (byte)(i + 1); p->B = i + 2; p->C = (short)(i + 3); p->D = i + 4.5; p->E = (byte)(i + 5);",
                "M(M(M(M(p->A, p->B), p->C), (long)(p->D * 2)), p->E)",
                Address("A") + Set("B", "-1") + Address("C") + Set("D", "System.BitConverter.Int64BitsToDouble(-1)") + Set("E", "255")),
            "Packed" => (
                "[StructLayout(LayoutKind.Sequential, Pack = 1)] public struct S { public byte A { get; set; } public long B; public short C { get; set; } }",
                "p->A = (byte)(i + 1); p->B = i * 100000000000L + 2; p->C = (short)(i + 3);",
                "M(M(p->A, p->B), p->C)",
                Set("A", "255") + Address("B") + Set("C", "-1")),
            "Nested" => (
                "public struct Inner { public byte X; public long Y { get; set; } } " +
                "public struct S { public byte A { get; set; } public Inner In { get; set; } public int D; }",
                "p->A = (byte)(i + 1); Inner v = default; v.X = (byte)(i + 2); v.Y = i + 3; p->In = v; p->D = i + 4;",
                "M(M(M(p->A, p->In.X), p->In.Y), p->D)",
                Set("A", "255") + Set("In", "new Inner { X = 255 }") + Address("D")),
            _ => (
                "public readonly record struct S(int P, long Q) { public readonly byte F; }",
                "*p = new S(i + 1, i * 100000000000L + 2);",
                "M(M(p->P, p->Q), p->F)",
                "public static int Offset_P(S* p) { *p = new S(-1, 0); return First(p); } " +
                "public static int Offset_Q(S* p) { *p = new S(0, -1); return First(p); } " +
                // The address of a readonly field is taken through Unsafe.
                "public static int Offset_F(S* p) => (int)((byte*)System.Runtime.CompilerServices.Unsafe.AsPointer(" +
                "ref System.Runtime.CompilerServices.Unsafe.AsRef(in p->F)) - (byte*)p);"),
        };

    private static string Source(string shape)
    {
        var (declaration, fill, sum, offsets) = Shape(shape);
        return ModuleTemplate
            .Replace("{{declaration}}", declaration, StringComparison.Ordinal)
            .Replace("{{fill}}", fill, StringComparison.Ordinal)
            .Replace("{{sum}}", sum, StringComparison.Ordinal)
            .Replace("{{offsets}}", offsets, StringComparison.Ordinal);
    }

    private static string Set(string name, string value) =>
        $"public static int Offset_{name}(S* p) {{ p->{name} = {value}; return First(p); }} ";

    private static string Address(string name) =>
        $"public static int Offset_{name}(S* p) => (int)((byte*)&p->{name} - (byte*)p); ";
}
