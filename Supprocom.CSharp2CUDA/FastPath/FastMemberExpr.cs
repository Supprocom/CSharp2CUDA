namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastMemberExpr(FastExpr Target, string MemberName, bool IsArrow, int Line) : FastExpr(Line);
