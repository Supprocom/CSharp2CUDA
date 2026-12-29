namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastStructSymbol(
    string Name,
    string EmittedName,
    FastFieldSymbol[] Fields,
    Dictionary<string, FastFieldSymbol> FieldsByName,
    FastStructDecl Declaration,
    string FilePath);
