namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastParenExpr(FastExpr Inner, int Line) : FastExpr(Line);
