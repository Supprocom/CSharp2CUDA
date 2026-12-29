namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastStructDecl(
    string Name,
    bool IsReadOnly,
    FastAttr[] Attributes,
    FastFieldDecl[] Fields,
    int Line,
    FastAccessibility Accessibility = FastAccessibility.Default,
    bool IsUnsafe = false);
