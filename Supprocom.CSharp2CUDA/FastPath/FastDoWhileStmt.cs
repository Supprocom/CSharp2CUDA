namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastDoWhileStmt(
    FastStmt Body,
    FastExpr Condition,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);
