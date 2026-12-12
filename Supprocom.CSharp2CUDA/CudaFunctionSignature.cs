using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaFunctionSignature(
    string ReturnType,
    ImmutableArray<CudaManifestParameter> Parameters,
    bool Multiline);
