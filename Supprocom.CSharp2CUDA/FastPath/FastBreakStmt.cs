namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastBreakStmt(int Line) : FastStmt(Line, Line);
