namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastExprStmt(FastExpr Expression, int Line, int EndLine) : FastStmt(Line, EndLine);
