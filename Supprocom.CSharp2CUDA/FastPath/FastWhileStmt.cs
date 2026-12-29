namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastWhileStmt(
    FastExpr Condition,
    FastStmt Body,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);
