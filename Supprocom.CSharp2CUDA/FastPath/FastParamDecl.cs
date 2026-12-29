namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastParamDecl(
    string Name,
    FastTypeRef Type,
    FastParamRefKind RefKind,
    FastAttr[] Attributes,
    int Line);
