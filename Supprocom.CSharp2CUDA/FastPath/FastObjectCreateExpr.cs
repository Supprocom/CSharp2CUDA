namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastObjectCreateExpr(
    FastTypeRef Type,
    FastCallArg[] Arguments,
    int Line) : FastExpr(Line);
