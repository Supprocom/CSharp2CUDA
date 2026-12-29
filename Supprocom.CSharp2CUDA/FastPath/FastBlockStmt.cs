namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastBlockStmt(FastStmt[] Statements, int Line, int EndLine) : FastStmt(Line, EndLine);
