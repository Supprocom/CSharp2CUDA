using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaCompiledImage(
    CudaImageKind kind,
    ImmutableArray<byte> bytes,
    string log,
    ImmutableArray<string> options,
    CudaTarget target)
{
    public CudaImageKind Kind { get; } = kind;
    public ImmutableArray<byte> Bytes { get; } = bytes;
    public string Log { get; } = log;
    public ImmutableArray<string> Options { get; } = options;
    public CudaTarget Target { get; } = target;
}
