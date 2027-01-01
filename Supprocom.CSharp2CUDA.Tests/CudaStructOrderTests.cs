using System.Collections.Immutable;
using System.Reflection;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Fields and auto-properties are stored in one sequence; the device structure must have the bytes where .NET has them.
// Translations/CudaStructOrderTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed unsafe class CudaStructOrderTests
{
    private const string Pairs = nameof(CudaStructOrderTests);
    private const string StructPointerCase = "struct_pointer_kernel";
    private const int Bytes = 1024;

    public static TheoryData<string> Shapes => new() { "Mixed", "Alternating", "Packed", "Nested", "Positional" };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void LayoutHasTheSizeAndOffsetsOfDotNet(string shape)
    {
        var compilation = CudaTestCompiler.CreateCompilation(CudaTranslationPairs.Source(Pairs, shape));
        var assembly = Load(compilation);
        var type = assembly.GetType("S")!;
        var units = compilation.SyntaxTrees
            .SelectMany(static tree => tree.GetRoot().DescendantNodes().OfType<ClassDeclarationSyntax>())
            .Where(static unit => string.Equals(unit.Identifier.ValueText, "Module", StringComparison.Ordinal))
            .ToArray();
        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();

        var plan = CudaEmissionPlan.Create(compilation, units, [], new CudaTranspilationOptions(), diagnostics);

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

    // Each shape's Cpu.Offset_name returns where .NET keeps that member: the address of a field (of a readonly one
    // through Unsafe), or the first byte a property's setter changes. The misaligned cases are on members that Pack =
    // 1 leaves at addresses their types do not allow. An in argument is a copy where the callee writes nothing and
    // returns no address, and so is the instance of such a readonly member. A version without struct methods refuses a
    // module that declares one, so only the cases that call them do.
    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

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
    [Fact]
    public void TranspileAssertsOffsetsWithoutAHeaderThatNvrtcLacks()
    {
        var cuda = CudaTestCompiler.Translate(CudaTranslationPairs.Source(Pairs, StructPointerCase));

        Assert.DoesNotContain("#include <stddef.h>", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda, "static_assert(CSHARP2CUDA_OFFSETOF(Entry, Value) == 8");
    }

    // The callee writes through a pointer to the misaligned member.
    [Fact]
    public void TranspileRefusesAMisalignedMemberPassedByRef()
    {
        var source = CudaTranslationPairs.Read(Pairs)["frame packed"]["C#"]
            .Replace("{{types}}", string.Empty, StringComparison.Ordinal)
            .Replace("{{C#}}", "Add(ref all[i].B); return all[i].B;", StringComparison.Ordinal);

        var result = CudaTestCompiler.Transpile(source);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA064");
        Assert.Equal(
            "input.cs(27,58): error CS2CUDA064: 'all[i].B' is not aligned to its size in its packed layout, so CUDA cannot use an address of it. Use a local copy and assign it back: 'var copy = all[i].B;', pass 'ref copy' or use the copy, then 'all[i].B = copy;'.",
            string.Join('\n', result.Diagnostics.Select(static item => item.ToString())));
    }

    private static Assembly Load(Microsoft.CodeAnalysis.CSharp.CSharpCompilation compilation)
    {
        using var image = new MemoryStream();
        var emit = compilation.Emit(image);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics));
        return Assembly.Load(image.ToArray());
    }
}
