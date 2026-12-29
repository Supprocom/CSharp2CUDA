namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastForStmt(
    FastLocalDeclStmt? Declaration,
    FastExpr[] Initializers,
    FastExpr? Condition,
    FastExpr[] Incrementors,
    FastStmt Body,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);
