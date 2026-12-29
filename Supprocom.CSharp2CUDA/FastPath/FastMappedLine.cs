using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.FastPath;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct FastMappedLine(
    string SourcePath,
    int SourceLine,
    string EscapedSourcePath);
