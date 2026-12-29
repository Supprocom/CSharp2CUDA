namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastIfStmt(
    FastExpr Condition,
    FastStmt ThenBranch,
    FastStmt? ElseBranch,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);
