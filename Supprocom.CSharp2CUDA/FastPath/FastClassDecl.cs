namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastClassDecl(
    string Name,
    bool IsStatic,
    bool IsUnsafe,
    FastAttr[] Attributes,
    FastStructDecl[] NestedStructs,
    FastFieldDecl[] Fields,
    FastMethodDecl[] Methods,
    int Line,
    FastAccessibility Accessibility = FastAccessibility.Default);
