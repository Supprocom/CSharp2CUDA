namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastUsingDirective(string Target, bool IsStatic, int Line, bool IsGlobal = false);
