namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastCallArg(FastExpr Expression, FastParamRefKind RefKind, int Line);
