using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaCompileRequest
{
    public required string Source { get; init; }
    public required string ProgramName { get; init; }
    public ImmutableArray<CudaHeader> Headers { get; init; } = [];
    public required CudaTarget Target { get; init; }
    public CudaCompileOptions Options { get; init; } = new();
}
