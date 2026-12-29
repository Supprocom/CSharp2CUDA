namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastSwitchSection(FastSwitchLabel[] Labels, FastStmt[] Statements, int Line);
