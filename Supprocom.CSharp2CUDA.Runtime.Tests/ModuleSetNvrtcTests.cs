using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Nvrtc")]
public sealed class ModuleSetNvrtcTests
{
    private const string Owner = """
        using Supprocom.CSharp2CUDA;
        public static class Owner
        {
            public struct Entry { public int Id; public double Weight; }

            [CudaDevice]
            public static int Shared(Entry entry) { return entry.Id + 1; }
        }
        """;

    private const string User = """
        using System;
        using Supprocom.CSharp2CUDA;
        public static unsafe class User
        {
            [CudaExternal]
            public struct Entry { public int Id; public double Weight; }

            [CudaExternal]
            public static int Shared(Entry entry) { throw new NotSupportedException(); }

            [CudaGlobal]
            public static void Kernel(Entry* entries, int* output)
            {
                output[0] = Shared(entries[0]);
            }
        }
        """;

    [Fact]
    public void BoundStubSetCompilesInOneModule()
    {
        var result = CudaTranspiler.TranspileSources(
        [
            new CudaSourceText("/set/owner.cs", Owner),
            new CudaSourceText("/set/user.cs", User),
        ]);
        Assert.True(result.Succeeded, string.Join("\n", result.Diagnostics));

        var image = new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = result.Source,
            ProgramName = "set.cu",
            Target = CudaTarget.Virtual(8, 6),
            Options = new CudaCompileOptions { Relocatable = true },
        });

        Assert.Equal(CudaImageKind.Ptx, image.Kind);
    }

    private static void AssertCompiles(string source)
    {
        var image = new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = source,
            ProgramName = "set.cu",
            Target = CudaTarget.Virtual(8, 6),
            Options = new CudaCompileOptions { Relocatable = true },
        });

        Assert.Equal(CudaImageKind.Ptx, image.Kind);
    }

    private static string Transpile(params string[] sources)
    {
        var result = CudaTranspiler.TranspileSources(
            sources.Select((text, index) => new CudaSourceText($"/set/u{index}.cs", text)));
        Assert.True(result.Succeeded, string.Join("\n", result.Diagnostics));
        return result.Source;
    }

    private const string PlainReadOnly = """
        using Supprocom.CSharp2CUDA;
        public static unsafe class Plain
        {
            public struct Holder { [CudaInlineArray(4)] public int* Items; }

            [CudaDevice]
            public static int Read(in Holder holder)
            {
                int* items = holder.Items;
                return items[1];
            }

            [CudaGlobal]
            public static void Kernel(Holder* holders, int* output) { output[0] = Read(in holders[0]); }
        }
        """;

    private const string WritableInstance = """
        using Supprocom.CSharp2CUDA;
        public static unsafe class Writable
        {
            public struct Holder { [CudaInlineArray(4)] public int* Items; }

            [CudaGlobal]
            public static void Fill(Holder* holders)
            {
                int* items = holders->Items;
                items[0] = 7;
            }
        }
        """;

    [Fact]
    public void InlineArrayFieldReadThroughAReadOnlyPlaceCompiles() =>
        AssertCompiles(Transpile(PlainReadOnly));

    [Fact]
    public void InlineArrayFieldReadThroughAWritablePlaceStaysWritable()
    {
        var source = Transpile(WritableInstance);

        Assert.DoesNotContain("const int*", source, StringComparison.Ordinal);
        AssertCompiles(source);
    }

    [Fact]
    public void ExternalPointerViewOfAnInlineArrayFieldCompilesThroughAReadOnlyPlace()
    {
        const string view = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static unsafe class ViewUser
            {
                [CudaExternal]
                public struct Holder { public int* Items; }

                [CudaDevice]
                public static int ReadView(in Holder holder)
                {
                    int* items = holder.Items;
                    return items[2];
                }

                [CudaGlobal]
                public static void ViewKernel(Holder* holders, int* output) { output[0] = ReadView(in holders[0]); }
            }
            """;

        AssertCompiles(Transpile(PlainReadOnly, view));
    }

    private const string NestedPlain = """
        using Supprocom.CSharp2CUDA;
        public static unsafe class Nested
        {
            public struct Node { [CudaInlineArray(3)] public int* Operands; public int Tag; }
            public struct Chain { [CudaInlineArray(4)] public Node* Nodes; }

            [CudaDevice]
            public static int Walk([CudaReadOnly] Chain* chain, int index)
            {
                Node* node = &chain->Nodes[index];
                int* operands = node->Operands;
                return operands[0] + node->Tag;
            }

            [CudaGlobal]
            public static void Run(Chain* chains, int* output) { output[0] = Walk(chains, 1); }
        }
        """;

    [Fact]
    public void ElementAddressOfAnInlineArrayFieldReadThroughAReadOnlyPlaceCompiles() =>
        AssertCompiles(Transpile(NestedPlain));

    [Fact]
    public void ExternalPointerViewsOfNestedInlineArraysCompileThroughAReadOnlyPlace()
    {
        const string view = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static unsafe class NestedView
            {
                [CudaExternal]
                public struct Node { public int* Operands; public int Tag; }
                [CudaExternal]
                public struct Chain { public Node* Nodes; }

                [CudaDevice]
                public static int WalkView([CudaReadOnly] Chain* chain, int index)
                {
                    Node* node = &chain->Nodes[index];
                    int* operands = node->Operands;
                    return operands[1] + node->Tag;
                }

                [CudaGlobal]
                public static void RunView(Chain* chains, int* output) { output[0] = WalkView(chains, 2); }
            }
            """;

        AssertCompiles(Transpile(NestedPlain, view));
    }
}
