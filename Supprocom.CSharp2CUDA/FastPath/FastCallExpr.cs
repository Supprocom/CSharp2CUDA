namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastCallExpr(FastExpr Callee, FastCallArg[] Arguments, int Line) : FastExpr(Line);
