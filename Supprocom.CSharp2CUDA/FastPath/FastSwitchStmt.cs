namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastSwitchStmt(
    FastExpr Expression,
    FastSwitchSection[] Sections,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);
