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
}
