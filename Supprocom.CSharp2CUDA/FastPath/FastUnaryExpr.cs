namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastUnaryExpr(FastTokenKind Operator, FastExpr Operand, bool IsPostfix, int Line) : FastExpr(Line);
