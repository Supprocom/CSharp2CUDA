namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastTernaryExpr(FastExpr Condition, FastExpr WhenTrue, FastExpr WhenFalse, int Line) : FastExpr(Line);
