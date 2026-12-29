namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastFieldDecl(
    string Name,
    FastTypeRef Type,
    bool IsStatic,
    bool IsConst,
    bool IsReadOnly,
    FastExpr? Initializer,
    int Line,
    FastAccessibility Accessibility = FastAccessibility.Default);
