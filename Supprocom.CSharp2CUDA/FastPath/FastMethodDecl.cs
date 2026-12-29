namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastMethodDecl(
    string Name,
    FastTypeRef ReturnType,
    FastParamDecl[] Parameters,
    FastAttr[] Attributes,
    FastBlockStmt? Body,
    bool IsArrowThrowNotSupported,
    bool IsMultilineParameterList,
    int SignatureLine,
    int OpenBraceLine,
    int CloseBraceLine,
    FastAccessibility Accessibility = FastAccessibility.Default);
