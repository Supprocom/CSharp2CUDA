namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastReturnStmt(FastExpr? Expression, int Line, int EndLine) : FastStmt(Line, EndLine);
