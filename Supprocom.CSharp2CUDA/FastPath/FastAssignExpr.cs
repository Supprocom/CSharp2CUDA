namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastAssignExpr(FastTokenKind Operator, FastExpr Target, FastExpr Value, int Line) : FastExpr(Line);
