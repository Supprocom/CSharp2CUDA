namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastBinaryExpr(FastTokenKind Operator, FastExpr Left, FastExpr Right, int Line) : FastExpr(Line);
