namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastDefaultExpr(FastTypeRef? Type, int Line) : FastExpr(Line);
