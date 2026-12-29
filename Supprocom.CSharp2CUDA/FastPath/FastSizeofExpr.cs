namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastSizeofExpr(FastTypeRef Type, int Line) : FastExpr(Line);
