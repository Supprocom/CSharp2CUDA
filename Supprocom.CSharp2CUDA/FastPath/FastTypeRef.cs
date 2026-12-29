namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastTypeRef(
    string Name,
    int PointerDepth,
    bool IsReadOnlySpan,
    FastTypeRef? TypeArgument,
    int Line);
