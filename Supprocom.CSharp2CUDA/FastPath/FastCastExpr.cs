namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastCastExpr(FastTypeRef TargetType, FastExpr Operand, int Line) : FastExpr(Line);
