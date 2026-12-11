using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

internal interface IBenchPipeline
{
    PipelineResult Run(IReadOnlyList<BenchPart> parts, ImmutableArray<CudaHeader> headers);
}
