using Supprocom.CSharp2CUDA;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.Runtime.CacheProbe;

// Transpiles one small fixed source through a CudaTranspileCache on the given directory. Prints one line per cache
// event ("event <Kind>") and then "sha <SourceSha256>".
internal static class TranspileProbe
{
    private const string Source = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class ProbeKernels
        {
            [CudaGlobal(Name = "scale")]
            public static void Scale(float* values, int count)
            {
                values[0] = count;
            }
        }
        """;

    internal static int Run(string cacheDirectory)
    {
        var store = new CudaCacheStore(new CudaCacheOptions
        {
            Directory = cacheDirectory,
            Events = cacheEvent => Console.Out.WriteLine($"event {cacheEvent.Kind}"),
        });
        var result = new CudaTranspileCache(store).TranspileSources([new CudaSourceText("Probe.cs", Source)]);
        Console.Out.WriteLine($"diagnostics {result.Diagnostics.Length}");
        Console.Out.WriteLine($"sha {result.SourceSha256}");
        return 0;
    }
}
