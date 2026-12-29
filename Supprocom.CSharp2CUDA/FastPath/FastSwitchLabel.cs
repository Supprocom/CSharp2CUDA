namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastSwitchLabel(FastExpr? Value, bool IsDefault, int Line);
