namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastParamSymbol(
    string Name,
    FastType Type,
    FastParamRefKind RefKind,
    bool IsReadOnly,
    bool IsRestrict,
    int Ordinal);
