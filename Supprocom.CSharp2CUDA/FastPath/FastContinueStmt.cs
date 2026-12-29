namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastContinueStmt(int Line) : FastStmt(Line, Line);
