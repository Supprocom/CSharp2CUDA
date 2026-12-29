namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastEmptyStmt(int Line) : FastStmt(Line, Line);
