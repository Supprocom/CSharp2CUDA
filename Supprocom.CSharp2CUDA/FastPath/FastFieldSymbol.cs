namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastFieldSymbol(
    string Name,
    FastType Type,
    int Line,
    bool IsReadOnly = false);
