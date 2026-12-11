using System.Collections.Immutable;
using System.Diagnostics;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

// This package's path: CudaCompileCache per part (virtual PTX or real cubin, relocatable), CudaLinkCache, CudaModule.Load.
internal sealed class PackagePipeline : IBenchPipeline
{
    private readonly CudaContext context;
    private readonly CudaDevice device;
    private readonly bool cubin;
    private readonly CudaCompiler compiler;
    private readonly CudaCacheStore store;
    private readonly List<CudaStageEvent> stages = [];
    private readonly CudaRuntimeEvents events;

    public PackagePipeline(CudaContext context, CudaDevice device, bool cubin, string cacheDirectory)
    {
        this.context = context;
        this.device = device;
        this.cubin = cubin;
        compiler = new CudaCompiler(CudaLibraries.Load());
        store = new CudaCacheStore(new CudaCacheOptions { Directory = cacheDirectory });
        events = new CudaRuntimeEvents(stages.Add);
    }

    public PipelineResult Run(IReadOnlyList<BenchPart> parts, ImmutableArray<CudaHeader> headers)
    {
        var (major, minor) = device.ComputeCapability;
        var compileCache = new CudaCompileCache(compiler, store, events);
        var linkCache = new CudaLinkCache(store, events);
        var timer = Stopwatch.StartNew();
        var images = new List<CudaCompiledImage>();
        foreach (var part in parts)
        {
            images.Add(
                compileCache.Compile(
                    new CudaCompileRequest
                    {
                        Source = part.Source,
                        ProgramName = string.Concat(part.Name, ".cu"),
                        Headers = headers,
                        Target = cubin ? CudaTarget.Real(major, minor) : CudaTarget.Virtual(major, minor),
                        Options = new CudaCompileOptions { Relocatable = true },
                    }));
        }
        var compileMilliseconds = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        var linked = linkCache.Link(
            context,
            images,
            new CudaLinkOptions { MaxRegisters = 160, OptimizationLevel = 4, ErrorLogBytes = 16384 });
        var linkMilliseconds = timer.Elapsed.TotalMilliseconds;
        timer.Restart();
        var module = CudaModule.Load(context, linked.AsSpan());
        var loadMilliseconds = timer.Elapsed.TotalMilliseconds;
        var sizes = new List<int>();
        foreach (var image in images)
            sizes.Add(image.Bytes.Length);
        return new PipelineResult(
            compileMilliseconds,
            linkMilliseconds,
            loadMilliseconds,
            Summarize(CudaStage.Compile),
            Summarize(CudaStage.Link),
            sizes,
            [.. linked],
            new PackageModule(module));
    }

    private string Summarize(CudaStage stage)
    {
        var hits = new List<bool>();
        foreach (var stageEvent in stages)
        {
            if (stageEvent.Stage == stage)
                hits.Add(stageEvent.CacheHit);
        }
        return PrPipeline.Summarize(hits);
    }
}
