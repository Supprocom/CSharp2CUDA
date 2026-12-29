namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastIndexExpr(FastExpr Target, FastExpr Index, int Line) : FastExpr(Line);
