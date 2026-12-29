namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastAssemblyAttr(
    string Name,
    bool IsGlobalQualified,
    FastAttrArg[] Arguments,
    int Line);
