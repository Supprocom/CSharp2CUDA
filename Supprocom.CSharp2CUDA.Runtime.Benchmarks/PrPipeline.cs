using System.Collections.Immutable;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

// PatternResearcher's compile, link and load path at e285deae: relocatable PTX per part through its PTX cache, one
// cubin link through the same cache, then cuModuleLoadData.
internal sealed class PrPipeline(CudaDevice device, string cacheDirectory) : IBenchPipeline
{
    public PipelineResult Run(IReadOnlyList<BenchPart> parts, ImmutableArray<CudaHeader> headers)
    {
        var (major, minor) = device.ComputeCapability;
        var timer = Stopwatch.StartNew();
        var ptxModules = new List<byte[]>();
        var hits = new List<bool>();
        foreach (var part in parts)
        {
            ptxModules.Add(
                PrPtxCache.GetOrCompileArtifact(
                    "ptx",
                    string.Concat(PrNvrtcCompiler.CompilerContractId, "\nrelocatable\n", "optimized\n", part.Name, "\n", part.Source),
                    major,
                    minor,
                    () => PrNvrtcCompiler.CompilePtx(part.Source, string.Concat(part.Name, ".cu"), major, minor, headers),
                    cacheDirectory,
                    out var hit));
            hits.Add(hit);
        }
        var compileMilliseconds = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        var cubin = PrModuleLinker.GetOrLink(ptxModules, major, minor, cacheDirectory, out var linkHit);
        var linkMilliseconds = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        LoadedModule? module = null;
        try
        {
            module = RawModule.Load(cubin);
            var loadMilliseconds = timer.Elapsed.TotalMilliseconds;
            var sizes = new List<int>();
            foreach (ref readonly var ptx in CollectionsMarshal.AsSpan(ptxModules))
                sizes.Add(ptx.Length);
            var result = new PipelineResult(
                compileMilliseconds,
                linkMilliseconds,
                loadMilliseconds,
                Summarize(hits),
                linkHit ? "hit" : "miss",
                sizes,
                cubin,
                module);
            module = null;
            return result;
        }
        finally
        {
            module?.Dispose();
        }
    }

    internal static string Summarize(List<bool> hits)
    {
        var count = 0;
        foreach (ref readonly var hit in CollectionsMarshal.AsSpan(hits))
            count += hit ? 1 : 0;
        return count == hits.Count ? "hit" : count == 0 ? "miss" : "mixed";
    }
}
